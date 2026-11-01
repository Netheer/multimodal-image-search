import hashlib
import io
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageCms


COLOR_CONFIG = dict(algorithm='cielab_kmeans_sqrt_v1', dimension=128, max_side=256,
                    white_point='D65', lut_bits=6, assignment='two_nearest_inverse_distance',
                    alpha_background='white', icc='srgb_with_rgb_fallback')
COLOR_DIMENSION = COLOR_CONFIG['dimension']
CODEBOOK_PATH = Path(__file__).resolve().parents[1] / '.cache/color/lab128_v1.npz'
LUT_BITS = COLOR_CONFIG['lut_bits']
LUT_SIZE = 1 << (3 * LUT_BITS)


def prepare_color_image(image):
    width, height = image.size
    scale = min(1.0, COLOR_CONFIG['max_side'] / max(width, height))
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    profile = image.info.get('icc_profile')
    if image.mode in ('P', 'PA', '1') or ('transparency' in image.info and 'A' not in image.getbands()):
        sample = image.convert('RGBA' if 'transparency' in image.info or image.mode == 'PA' else 'RGB')
    else:
        sample = image
    try:
        small = sample.resize(size, Image.Resampling.BOX)
    except ValueError:
        small = sample.convert('RGB').resize(size, Image.Resampling.BOX)
    alpha = small.getchannel('A') if 'A' in small.getbands() else None
    if alpha is not None:
        small = small.convert('L' if small.mode == 'LA' else 'RGB')
    rgb = None
    if profile:
        try:
            rgb = ImageCms.profileToProfile(small, ImageCms.ImageCmsProfile(io.BytesIO(profile)),
                                            ImageCms.createProfile('sRGB'), outputMode='RGB')
        except (ValueError, TypeError, OSError, ImageCms.PyCMSError):

            rgb = None
    if rgb is None:
        rgb = small.convert('RGB')
    if alpha is not None:
        rgb = Image.composite(rgb, Image.new('RGB', rgb.size, 'white'), alpha)
    return rgb


def srgb_to_lab(rgb):
    rgb = np.asarray(rgb, dtype=np.float32) / np.float32(255.0)
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    matrix = np.array([[0.4124564, 0.3575761, 0.1804375],
                       [0.2126729, 0.7151522, 0.0721750],
                       [0.0193339, 0.1191920, 0.9503041]], dtype=np.float32)
    xyz = (linear @ matrix.T) / np.array([0.95047, 1.0, 1.08883], dtype=np.float32)
    delta = np.float32(6 / 29)
    f = np.where(xyz > delta ** 3, np.cbrt(xyz), xyz / (3 * delta ** 2) + 4 / 29)
    return np.stack((116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]),
                     200 * (f[..., 1] - f[..., 2])), axis=-1).astype(np.float32, copy=False)


@lru_cache(maxsize=1)
def load_codebook():
    if not CODEBOOK_PATH.is_file():
        raise FileNotFoundError(f'Color codebook missing: {CODEBOOK_PATH}; run train_color_codebook.py')
    data = CODEBOOK_PATH.read_bytes()
    with np.load(io.BytesIO(data), allow_pickle=False) as archive:
        centers = archive['centers'].astype(np.float32, copy=False)
        first = archive['first']
        second = archive['second']
        weight_second = archive['weight_second'].astype(np.float32, copy=False)
        metadata = json.loads(archive['metadata'].item())
    if (centers.shape != (COLOR_DIMENSION, 3) or first.shape != (LUT_SIZE,) or second.shape != (LUT_SIZE,)
            or weight_second.shape != (LUT_SIZE,) or first.dtype != np.uint8 or second.dtype != np.uint8
            or first.max() >= COLOR_DIMENSION or second.max() >= COLOR_DIMENSION
            or not np.isfinite(centers).all() or not np.isfinite(weight_second).all()
            or weight_second.min() < 0 or weight_second.max() > 0.5 + 1e-6
            or metadata['configuration'] != COLOR_CONFIG):
        raise ValueError('Invalid or incompatible color codebook')
    cost = np.linalg.norm(centers[:, None, :] - centers[None, :, :], axis=-1)
    for array in (centers, first, second, weight_second, cost):
        array.setflags(write=False)
    return dict(centers=centers, first=first, second=second, weight_second=weight_second,
                cost=cost, metadata=metadata, sha256=hashlib.sha256(data).hexdigest())


def color_config():
    return {**COLOR_CONFIG, 'codebook_sha256': load_codebook()['sha256']}


def color_embedding(image):
    rgb = np.asarray(prepare_color_image(image), dtype=np.uint8).reshape(-1, 3)
    codebook = load_codebook()
    quantized = rgb.astype(np.uint32) >> (8 - LUT_BITS)
    code = (quantized[:, 0] << (2 * LUT_BITS)) | (quantized[:, 1] << LUT_BITS) | quantized[:, 2]
    w = codebook['weight_second'][code]
    histogram = (np.bincount(codebook['first'][code], weights=1.0 - w, minlength=COLOR_DIMENSION)
                 + np.bincount(codebook['second'][code], weights=w, minlength=COLOR_DIMENSION))
    histogram = histogram.astype(np.float32) / np.float32(len(rgb))
    return np.sqrt(histogram)


def distribution(embedding):
    vector = np.asarray(embedding, dtype=np.float64)
    if vector.shape != (COLOR_DIMENSION,) or not np.isfinite(vector).all() or (vector < 0).any():
        raise ValueError('Invalid color embedding')
    p = vector * vector
    if p.sum() <= 0:
        raise ValueError('Empty color embedding')
    return p / p.sum()


def integer_mass(p, units):
    """Largest-remainder rounding preserves total integer mass exactly."""
    scaled = p * units
    mass = np.floor(scaled).astype(np.int64)
    left = units - int(mass.sum())
    if left:
        order = np.argsort(-(scaled - mass), kind='stable')
        mass[order[:left]] += 1
    return mass


@lru_cache(maxsize=4)
def integer_cost(scale):
    return np.rint(load_codebook()['cost'].astype(np.float64) * scale).astype(np.int64)


def wasserstein_distance(query, candidate, *, mass_units=1_000_000, cost_scale=10_000):
    import networkx as nx

    if mass_units <= 0 or cost_scale <= 0:
        raise ValueError('Mass and cost scales must be positive')
    a = integer_mass(distribution(query), mass_units)
    b = integer_mass(distribution(candidate), mass_units)
    diff = a - b
    surplus = np.flatnonzero(diff > 0)
    deficit = np.flatnonzero(diff < 0)
    if not len(surplus):
        return 0.0
    cost = integer_cost(cost_scale)
    graph = nx.DiGraph()
    for i in surplus:
        graph.add_node(int(i), demand=-int(diff[i]))
    for j in deficit:
        graph.add_node(int(j), demand=-int(diff[j]))
    graph.add_weighted_edges_from((int(i), int(j), int(cost[i, j])) for i in surplus for j in deficit)
    total, _ = nx.network_simplex(graph)
    return float(total) / (mass_units * cost_scale)


def color_candidates(query, embeddings, count=300, block_rows=32768):
    query = np.asarray(query, dtype=np.float32)
    distribution(query)
    if embeddings.ndim != 2 or embeddings.shape[1] != COLOR_DIMENSION or count < 1 or block_rows < 1:
        raise ValueError('Invalid color gallery or candidate count')
    indices = np.empty(0, dtype=np.int64)
    scores = np.empty(0, dtype=np.float32)
    for offset in range(0, len(embeddings), block_rows):
        block = np.asarray(embeddings[offset:offset + block_rows], dtype=np.float32)
        values = block @ query
        if not np.isfinite(values).all():
            raise ValueError('Invalid color gallery values')
        ids = np.arange(offset, offset + len(block), dtype=np.int64)
        indices = np.concatenate((indices, ids))
        scores = np.concatenate((scores, values))
        if len(indices) > count:
            keep = np.argpartition(-scores, count - 1)[:count]
            indices, scores = indices[keep], scores[keep]
    order = np.lexsort((indices, -scores))
    return indices[order], scores[order]


def _transport_batch(query, embeddings):
    return np.array([wasserstein_distance(query, candidate) for candidate in embeddings], dtype=np.float32)


def rerank_color(query, embeddings, candidate_indices, tau=20.0, workers=1, executor=None):
    if tau <= 0 or workers < 1:
        raise ValueError('tau and workers must be positive')
    indices = np.asarray(candidate_indices, dtype=np.int64)
    if indices.ndim != 1 or (indices < 0).any() or (indices >= len(embeddings)).any():
        raise ValueError('Invalid candidate indices')
    candidates = np.asarray(embeddings[indices], dtype=np.float32)
    if len(candidates) < 2 or (workers == 1 and executor is None):
        distances = _transport_batch(query, candidates)
    else:
        chunks = np.array_split(candidates, min(len(candidates), max(1, workers * 4)))
        if executor is not None:
            futures = [executor.submit(_transport_batch, query, chunk) for chunk in chunks]
            distances = np.concatenate([future.result() for future in futures])
        else:

            with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
                futures = [pool.submit(_transport_batch, query, chunk) for chunk in chunks]
                distances = np.concatenate([future.result() for future in futures])
    order = np.lexsort((indices, distances))
    return indices[order], distances[order], np.exp(-distances[order] / tau)


def search_color(query, embeddings, candidate_count=300, top_k=20, tau=20.0, workers=1, executor=None):
    if top_k < 1 or candidate_count < top_k:
        raise ValueError('candidate_count must be >= top_k >= 1')
    candidates, _ = color_candidates(query, embeddings, candidate_count)
    indices, distances, similarities = rerank_color(query, embeddings, candidates, tau, workers, executor)
    return indices[:top_k], distances[:top_k], similarities[:top_k]
