import logging
import numpy as np
from typing import Tuple

logger = logging.getLogger(__name__)


def print_q(shhhh: bool, message: str, *args) -> None:
    """Conditional logger used across the package.

    Prints (via logger.info) when `shhhh` is False.
    """
    if shhhh is False:
        logger.info(message, *args)


def sort_ndarray(thingy: np.ndarray) -> np.ndarray:
    if len(thingy.shape) == 1:
        return np.sort(thingy)
    return thingy[np.argsort(thingy[:, 0])]


def kfold_indices(data: np.ndarray, k: int, random_seed: int = 42) -> Tuple[list, np.ndarray]:
    """Create k fold train/test index pairs and return unused indices.

    This mirrors the behaviour used in the original module: it only uses
    the first `fold_size * k` observations, returning the remainder as `unused`.
    """
    fold_size = len(data) // k
    indices = np.arange(fold_size * k)
    unused = np.arange(start=fold_size * k, stop=len(data))
    folds = []
    sampled = []
    rng = np.random.default_rng(seed=random_seed)
    for i in range(k):
        available = np.setdiff1d(ar1=indices, ar2=sampled, assume_unique=True)
        test_indices = sort_ndarray(rng.choice(a=available, size=fold_size, replace=False, shuffle=True))
        train_indices = sort_ndarray(np.setdiff1d(ar1=indices, ar2=test_indices, assume_unique=True))
        folds.append((train_indices, test_indices))
        sampled = np.concatenate((sampled, test_indices))
    return folds, unused


def kfold_indices_by_treatment(data_g0: np.ndarray, data_g1: np.ndarray, k: int, random_seed: int = 42) -> Tuple[list, np.ndarray, np.ndarray]:
    """Create cross-fitting indices for two treatment groups and return unused indices for each group.

    Returns folds as tuples (train_g0, test_g0, train_g1, test_g1) and unused arrays for g0 and g1.
    """
    fold_size_g0 = len(data_g0) // k
    fold_size_g1 = len(data_g1) // k
    indices_g0 = np.arange(fold_size_g0 * k)
    indices_g1 = np.arange(start=len(data_g0), stop=len(data_g0) + fold_size_g1 * k)
    unused_g0 = np.arange(start=fold_size_g0 * k, stop=len(data_g0))
    unused_g1 = np.arange(start=len(data_g0) + fold_size_g1 * k, stop=len(data_g0) + len(data_g1))

    folds = []
    sampled_g0 = []
    sampled_g1 = []
    rng = np.random.default_rng(seed=random_seed)
    for i in range(k):
        available_g0 = np.setdiff1d(ar1=indices_g0, ar2=sampled_g0, assume_unique=True)
        available_g1 = np.setdiff1d(ar1=indices_g1, ar2=sampled_g1, assume_unique=True)
        test_indices_g0 = sort_ndarray(rng.choice(a=available_g0, size=fold_size_g0, replace=False, shuffle=True))
        test_indices_g1 = sort_ndarray(rng.choice(a=available_g1, size=fold_size_g1, replace=False, shuffle=True))
        train_indices_g0 = sort_ndarray(np.setdiff1d(ar1=indices_g0, ar2=test_indices_g0, assume_unique=True))
        train_indices_g1 = sort_ndarray(np.setdiff1d(ar1=indices_g1, ar2=test_indices_g1, assume_unique=True))
        folds.append((train_indices_g0, test_indices_g0, train_indices_g1, test_indices_g1))
        sampled_g0 = sort_ndarray(np.concatenate((sampled_g0, test_indices_g0)))
        sampled_g1 = sort_ndarray(np.concatenate((sampled_g1, test_indices_g1)))
    return folds, unused_g0, unused_g1


def kfold_indices_by_treatment_4(data_g_d0_t0: np.ndarray, data_g_d0_t1: np.ndarray, data_g_d1_t0: np.ndarray, data_g_d1_t1: np.ndarray, k: int, random_seed: int = 42):
    """Create cross-fitting indices for four groups (DiD repeated cross-section).

    Returns folds as tuples of 8 arrays and unused arrays for each group.
    """
    fold_size_g_d0_t0 = len(data_g_d0_t0) // k
    fold_size_g_d0_t1 = len(data_g_d0_t1) // k
    fold_size_g_d1_t0 = len(data_g_d1_t0) // k
    fold_size_g_d1_t1 = len(data_g_d1_t1) // k

    indices_g_d0_t0 = np.arange(fold_size_g_d0_t0 * k)
    indices_g_d0_t1 = np.arange(start=len(data_g_d0_t0), stop=len(data_g_d0_t0) + fold_size_g_d0_t1 * k)
    indices_g_d1_t0 = np.arange(start=len(data_g_d0_t0) + len(data_g_d0_t1), stop=len(data_g_d0_t0) + len(data_g_d0_t1) + fold_size_g_d1_t0 * k)
    indices_g_d1_t1 = np.arange(start=len(data_g_d0_t0) + len(data_g_d0_t1) + len(data_g_d1_t0), stop=len(data_g_d0_t0) + len(data_g_d0_t1) + len(data_g_d1_t0) + fold_size_g_d1_t1 * k)

    unused_g_d0_t0 = np.arange(start=fold_size_g_d0_t0 * k, stop=len(data_g_d0_t0))
    unused_g_d0_t1 = np.arange(start=len(data_g_d0_t0) + fold_size_g_d0_t1 * k, stop=len(data_g_d0_t0) + len(data_g_d0_t1))
    unused_g_d1_t0 = np.arange(start=len(data_g_d0_t0) + len(data_g_d0_t1) + fold_size_g_d1_t0 * k, stop=len(data_g_d0_t0) + len(data_g_d0_t1) + len(data_g_d1_t0))
    unused_g_d1_t1 = np.arange(start=len(data_g_d0_t0) + len(data_g_d0_t1) + len(data_g_d1_t0) + fold_size_g_d1_t1 * k, stop=len(data_g_d0_t0) + len(data_g_d0_t1) + len(data_g_d1_t0) + len(data_g_d1_t1))

    folds = []
    sampled_g_d0_t0 = []
    sampled_g_d0_t1 = []
    sampled_g_d1_t0 = []
    sampled_g_d1_t1 = []
    rng = np.random.default_rng(seed=random_seed)
    for i in range(k):
        available_g_d0_t0 = np.setdiff1d(ar1=indices_g_d0_t0, ar2=sampled_g_d0_t0, assume_unique=True)
        available_g_d0_t1 = np.setdiff1d(ar1=indices_g_d0_t1, ar2=sampled_g_d0_t1, assume_unique=True)
        available_g_d1_t0 = np.setdiff1d(ar1=indices_g_d1_t0, ar2=sampled_g_d1_t0, assume_unique=True)
        available_g_d1_t1 = np.setdiff1d(ar1=indices_g_d1_t1, ar2=sampled_g_d1_t1, assume_unique=True)
        test_indices_g_d0_t0 = sort_ndarray(rng.choice(a=available_g_d0_t0, size=fold_size_g_d0_t0, replace=False, shuffle=True))
        test_indices_g_d0_t1 = sort_ndarray(rng.choice(a=available_g_d0_t1, size=fold_size_g_d0_t1, replace=False, shuffle=True))
        test_indices_g_d1_t0 = sort_ndarray(rng.choice(a=available_g_d1_t0, size=fold_size_g_d1_t0, replace=False, shuffle=True))
        test_indices_g_d1_t1 = sort_ndarray(rng.choice(a=available_g_d1_t1, size=fold_size_g_d1_t1, replace=False, shuffle=True))

        train_indices_g_d0_t0 = sort_ndarray(np.setdiff1d(ar1=indices_g_d0_t0, ar2=test_indices_g_d0_t0, assume_unique=True))
        train_indices_g_d0_t1 = sort_ndarray(np.setdiff1d(ar1=indices_g_d0_t1, ar2=test_indices_g_d0_t1, assume_unique=True))
        train_indices_g_d1_t0 = sort_ndarray(np.setdiff1d(ar1=indices_g_d1_t0, ar2=test_indices_g_d1_t0, assume_unique=True))
        train_indices_g_d1_t1 = sort_ndarray(np.setdiff1d(ar1=indices_g_d1_t1, ar2=test_indices_g_d1_t1, assume_unique=True))

        folds.append((train_indices_g_d0_t0, test_indices_g_d0_t0, train_indices_g_d0_t1, test_indices_g_d0_t1, train_indices_g_d1_t0, test_indices_g_d1_t0, train_indices_g_d1_t1, test_indices_g_d1_t1))

        sampled_g_d0_t0 = sort_ndarray(np.concatenate((sampled_g_d0_t0, test_indices_g_d0_t0)))
        sampled_g_d0_t1 = sort_ndarray(np.concatenate((sampled_g_d0_t1, test_indices_g_d0_t1)))
        sampled_g_d1_t0 = sort_ndarray(np.concatenate((sampled_g_d1_t0, test_indices_g_d1_t0)))
        sampled_g_d1_t1 = sort_ndarray(np.concatenate((sampled_g_d1_t1, test_indices_g_d1_t1)))

    return folds, unused_g_d0_t0, unused_g_d0_t1, unused_g_d1_t0, unused_g_d1_t1


def normalize_stacking_coefs(results: dict) -> dict:
    """Normalize stacking-coefficient outputs across `plr`/`irm`/`DiDcs` return formats.

    Returns a dictionary with two keys:
    - ``g``: a mapping of nuisance-`g` keys to their stacking coefficients (may contain multiple entries,
      e.g. for DiD: ``g_d0_t0 stacking coefs``, ``g_d0_t1 stacking coefs``...)
    - ``m``: the stacking coefficients for the ``m`` nuisance (or ``None`` if absent)

    This helper is deliberately permissive: it looks for any result keys containing
    the substring ``'stacking coefs'`` and splits them into ``g`` vs ``m`` based on a
    simple name check.
    """
    g_map = {}
    m_val = None
    for k, v in (results or {}).items():
        if isinstance(k, str) and 'stacking coefs' in k:
            kl = k.lower()
            if kl.startswith('m ') or kl.startswith('m_') or kl.startswith('m') and 'm ' in kl:
                m_val = v
            elif kl.startswith('g') or kl.startswith('g_') or 'g_d' in kl or 'g_d0' in kl:
                g_map[k] = v
            else:
                # fallback: classify by presence of 'm' token
                if ' m ' in kl or kl.split()[0] == 'm':
                    m_val = v
                else:
                    g_map[k] = v

    return {'g': g_map, 'm': m_val}
