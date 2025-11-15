import jax
import jax.numpy as jnp
from jax import jit
from functools import partial
import numpy as np
import re
import json
from typing import List, Optional, Tuple
from gensim.models import KeyedVectors
import gensim.downloader as api
from pathlib import Path
import os
import urllib.request
import logging
import io
from contextlib import contextmanager, redirect_stdout, redirect_stderr

from .helper import (
    _labels_to_one_hot_jax,
    _estimate_uc_error_interval_safe,
    _subsample_data,
    _average_results,
)


# --- Module-level caches to avoid repeated downloads/loads within a process ---
_KV_CACHE = {}
_SIM_CACHE = {}


def _get_cache_root(cache_dir: Optional[str]) -> Path:
    return Path(cache_dir) if cache_dir is not None else Path.home() / ".cache" / "calibration"


@contextmanager
def _quiet_download_env(cache_dir: Optional[str] = None):
    """Suppress stdout/stderr and gensim logs during large model downloads.

    Also sets GENSIM_DATA_DIR to a stable location so downloads are cached on disk.
    """
    prev_level = logging.getLogger("gensim").level
    logging.getLogger("gensim").setLevel(logging.ERROR)

    # Ensure a persistent gensim data directory for caching
    prev_gensim_dir = os.environ.get("GENSIM_DATA_DIR")
    try:
        if cache_dir is not None:
            gensim_dir = _get_cache_root(cache_dir) / "gensim-data"
        else:
            gensim_dir = _get_cache_root(None) / "gensim-data"
        gensim_dir.mkdir(parents=True, exist_ok=True)
        os.environ["GENSIM_DATA_DIR"] = gensim_dir.as_posix()

        # Many progress bars honor this flag
        prev_tqdm_disable = os.environ.get("TQDM_DISABLE")
        os.environ["TQDM_DISABLE"] = "1"

        # Silence stdout/stderr during the download
        with open(os.devnull, "w") as devnull:
            with redirect_stdout(devnull), redirect_stderr(devnull):
                yield
    finally:
        logging.getLogger("gensim").setLevel(prev_level)
        if prev_gensim_dir is not None:
            os.environ["GENSIM_DATA_DIR"] = prev_gensim_dir
        else:
            os.environ.pop("GENSIM_DATA_DIR", None)
        if 'prev_tqdm_disable' in locals() and prev_tqdm_disable is not None:
            os.environ["TQDM_DISABLE"] = prev_tqdm_disable
        else:
            os.environ.pop("TQDM_DISABLE", None)


def compute_cosine_similarity_matrix(embeddings_np: np.ndarray) -> np.ndarray:
    """Compute cosine similarity matrix from class embeddings (C, d).

    Returns a (C, C) matrix with entries in [-1, 1].
    """
    E = embeddings_np.astype(np.float32)
    # Normalize rows to unit norm
    norms = np.linalg.norm(E, axis=1, keepdims=True) + 1e-12
    E_norm = E / norms
    sim = np.matmul(E_norm, E_norm.T)
    # Clip numeric drift
    np.clip(sim, -1.0, 1.0, out=sim)
    return sim


@partial(jit, static_argnames=["n_classes"]) 
def _get_w2v_util_arrays(probabilities, true_labels_one_hot, similarity_matrix, n_classes: int):
    """Compute realized and vectorized utility for Word2Vec similarity.

    For a probability vector p and class similarity S (C,C), define for outcome j:
        u(p, e_j) = sum_i p_i * S[i, j].
    Then vec_u(p) = p^T S (length C), realized utility is vec_u[p][j].
    """
    n_samples = probabilities.shape[0]
    # Ensure similarity is JAX array with matching dtype
    S = jnp.asarray(similarity_matrix, dtype=probabilities.dtype)
    # vectorized_u = probabilities @ S
    vectorized_u_array = probabilities @ S
    true_class_indices = jnp.argmax(true_labels_one_hot, axis=1)
    realized_utility_array = vectorized_u_array[jnp.arange(n_samples), true_class_indices]
    return realized_utility_array, vectorized_u_array


def calculate_uc_word2vec(
    probabilities_np: np.ndarray,
    true_labels_indices_np: np.ndarray,
    *,
    w2v_model_path: Optional[str] = None,
    gensim_model_name: Optional[str] = "word2vec-google-news-300",
    w2v_binary: Optional[bool] = None,
    use_subsampling=True,
    max_samples=1000,
    num_subsamples=5,
    seed=42,
    cache_dir: Optional[str] = None,
):
    """Compute UC error for Word2Vec utility (always builds embeddings via gensim).

    - Loads ImageNet-1K class names (canonical order) from imagenet_class_index_json.
    - Loads a Word2Vec KeyedVectors model (either from w2v_model_path or gensim_model_name).
    - Builds class embeddings and cosine similarity S (C×C), then computes UC.
    """
    # Default to downloading a pre-trained model via gensim if none provided
    if w2v_model_path is None and gensim_model_name is None:
        gensim_model_name = "word2vec-google-news-300"

    # Build S once per call (reuse across subsamples)
    _, S_np = build_imagenet_word2vec_similarity_builtin(
        w2v_model_path=w2v_model_path,
        gensim_model_name=gensim_model_name,
        binary=w2v_binary,
        cache_dir=cache_dir,
    )
    S_jnp = jnp.asarray(S_np)

    def _calc_for_data(probs, labels):
        n_samples_data, n_classes = probs.shape
        probs_j = jnp.asarray(probs)
        thot = _labels_to_one_hot_jax(jnp.asarray(labels), n_classes)
        r_u, v_u = _get_w2v_util_arrays(probs_j, thot, S_jnp, n_classes)
        error, vmin, vmax = _estimate_uc_error_interval_safe(probs_j, r_u, v_u, n_samples_data)
        example_vec_u = v_u[0] if n_samples_data > 0 else jnp.zeros(n_classes, dtype=probs_j.dtype)
        return error, vmin, vmax, example_vec_u

    if use_subsampling:
        subs = _subsample_data(
            probabilities_np, true_labels_indices_np, max_samples, num_subsamples, seed
        )
        results = [_calc_for_data(p, l) for p, l in subs]
        return _average_results(results)
    else:
        return _calc_for_data(probabilities_np, true_labels_indices_np)


# ---- ImageNet label handling and Word2Vec embedding builders ----

def _tokenize_label(label: str) -> List[str]:
    txt = re.sub(r"[_-]+", " ", label.lower())
    return re.findall(r"[a-z0-9]+", txt)


def load_imagenet_class_names_builtin(cache_dir: Optional[str] = None) -> List[str]:
    """Load canonical ImageNet-1K class names from the PyTorch hub list.

    Downloads 'imagenet_classes.txt' from the PyTorch hub repo if not cached,
    and returns the 1000 class names in canonical order.
    """
    url = "https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt"
    cache_root = Path(cache_dir) if cache_dir is not None else Path.home() / ".cache" / "calibration"
    cache_root.mkdir(parents=True, exist_ok=True)
    classes_path = cache_root / "imagenet_classes.txt"
    if not classes_path.exists():
        urllib.request.urlretrieve(url, classes_path.as_posix())
    with open(classes_path.as_posix(), "r") as f:
        names = [line.strip() for line in f if line.strip()]
    if len(names) != 1000:
        raise ValueError("Downloaded imagenet_classes.txt does not contain 1000 classes.")
    return names


def _load_gensim_vectors(
    w2v_model_path: Optional[str] = None,
    gensim_model_name: Optional[str] = None,
    binary: Optional[bool] = None,
    cache_dir: Optional[str] = None,
):
    """Load a gensim KeyedVectors model from a file path or downloader name.

    - If w2v_model_path is provided, uses KeyedVectors.load_word2vec_format.
    - Else if gensim_model_name is provided, uses gensim.downloader.load().
    """
    # Build cache key
    if w2v_model_path is not None:
        key = ("path", os.path.abspath(w2v_model_path))
    else:
        key = ("name", gensim_model_name or "")

    if key in _KV_CACHE:
        return _KV_CACHE[key]

    if w2v_model_path is not None:
        if binary is None:
            binary = w2v_model_path.endswith(".bin")
        kv = KeyedVectors.load_word2vec_format(w2v_model_path, binary=binary)
        _KV_CACHE[key] = kv
        return kv
    if gensim_model_name is not None:
        with _quiet_download_env(cache_dir):
            kv = api.load(gensim_model_name)  # e.g., 'word2vec-google-news-300'
        _KV_CACHE[key] = kv
        return kv
    raise ValueError("Provide either w2v_model_path or gensim_model_name for loading Word2Vec model.")


def build_embeddings_for_labels(labels: List[str], kv) -> np.ndarray:
    """Average in-vocab token vectors for each label to get class embeddings.

    Returns an array E with shape (C, d), possibly with zero vectors for all-OOV labels.
    """
    d = int(kv.vector_size)
    embs = []
    for name in labels:
        toks = [t for t in _tokenize_label(name) if t in kv]
        if toks:
            vec = np.mean([kv[t] for t in toks], axis=0).astype(np.float32)
        else:
            vec = np.zeros(d, dtype=np.float32)
        embs.append(vec)
    E = np.stack(embs, axis=0)
    return E


def build_similarity_from_embeddings(E: np.ndarray) -> np.ndarray:
    return compute_cosine_similarity_matrix(E)


def build_imagenet_word2vec_similarity_builtin(
    *,
    w2v_model_path: Optional[str] = None,
    gensim_model_name: Optional[str] = None,
    binary: Optional[bool] = None,
    cache_dir: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build (E, S) for ImageNet-1K using Word2Vec and builtin class names.

    - Loads ImageNet-1K class names from PyTorch hub list (cached under ~/.cache/calibration).
    - Loads a Word2Vec KeyedVectors model (local path or downloader).
    - Builds class embeddings and cosine similarity.
    """
    labels = load_imagenet_class_names_builtin(cache_dir)

    # Check in-memory similarity cache first
    model_key = os.path.abspath(w2v_model_path) if w2v_model_path is not None else (gensim_model_name or "")
    sim_cache_key = (model_key, len(labels))
    if sim_cache_key in _SIM_CACHE:
        E_cached, S_cached = _SIM_CACHE[sim_cache_key]
        return E_cached, S_cached

    # Check on-disk cache for E and S
    cache_root = _get_cache_root(cache_dir) / "w2v"
    cache_root.mkdir(parents=True, exist_ok=True)
    fname_prefix = (
        Path(w2v_model_path).stem if w2v_model_path is not None else (gensim_model_name or "model")
    )
    E_path = cache_root / f"imagenet_{fname_prefix}_E.npy"
    S_path = cache_root / f"imagenet_{fname_prefix}_S.npy"
    if E_path.exists() and S_path.exists():
        try:
            E = np.load(E_path.as_posix())
            S = np.load(S_path.as_posix())
            _SIM_CACHE[sim_cache_key] = (E, S)
            return E, S
        except Exception:
            # Fall back to rebuilding if cache is corrupted
            pass

    kv = _load_gensim_vectors(
        w2v_model_path=w2v_model_path,
        gensim_model_name=gensim_model_name,
        binary=binary,
        cache_dir=cache_dir,
    )
    E = build_embeddings_for_labels(labels, kv)
    S = build_similarity_from_embeddings(E)

    # Save to disk for reuse across processes
    try:
        np.save(E_path.as_posix(), E)
        np.save(S_path.as_posix(), S)
    except Exception:
        # Non-fatal if we cannot write cache
        pass

    _SIM_CACHE[sim_cache_key] = (E, S)
    return E, S


