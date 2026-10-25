import importlib.util
import logging
import os
import sys
from contextlib import nullcontext
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HUB = ROOT / '.cache' / 'huggingface' / 'hub'
os.environ.setdefault('HF_HOME', str(HUB.parent))
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')

MODELS = {
    'siglip2': ('google/siglip2-base-patch16-naflex', 'b53b807d3a2d5e2b3911292f2d69e5341cdc064c', 768),
    'qwen': ('Qwen/Qwen3-VL-Embedding-2B', '9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda', 2048),
    'mobileclip2': ('apple/MobileCLIP2-S0', '3136ea51c8ed56b9f9abfab04cb816735aaad6cb', 512),
}


class _RaisePreprocessError(logging.Handler):
    def emit(self, record):
        raise RuntimeError(record.getMessage())


def linearize_qwen_patch_projection(model):
    """One independent Conv3d kernel per pre-extracted patch is a linear map."""
    import torch

    patch = model.visual.patch_embed
    conv = patch.proj
    if not isinstance(conv, torch.nn.Conv3d) or conv.stride != conv.kernel_size or conv.padding != (0, 0, 0) or conv.dilation != (1, 1, 1) or conv.groups != 1:
        raise RuntimeError('Unexpected Qwen patch projection; cannot replace safely')
    input_dim = conv.weight[0].numel()

    def forward(hidden_states):
        return torch.nn.functional.linear(hidden_states.reshape(-1, input_dim).to(conv.weight.dtype),
                                           conv.weight.flatten(1), conv.bias)

    patch.forward = forward


class SemanticEncoder:
    def __init__(self, key, *, max_num_patches=576, qwen_max_pixels=512 * 32 * 32,
                 qwen_patch_proj='linear', qwen_sdpa='no-cudnn'):
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required')
        self.torch = torch
        self.key = key
        self.device = 'cuda'
        model_id, self.revision, self.dimension = MODELS[key]
        self.snapshot = HUB / ('models--' + model_id.replace('/', '--')) / 'snapshots' / self.revision
        if not self.snapshot.is_dir():
            raise FileNotFoundError(self.snapshot)
        self.max_num_patches = max_num_patches
        self.qwen_max_pixels = qwen_max_pixels
        self.qwen_patch_proj = qwen_patch_proj
        self.qwen_sdpa = qwen_sdpa
        self.dtype = torch.bfloat16
        if key == 'siglip2':
            from transformers import Siglip2Model, Siglip2Processor

            self.processor = Siglip2Processor.from_pretrained(self.snapshot, local_files_only=True, use_fast=True)
            self.model = Siglip2Model.from_pretrained(self.snapshot, local_files_only=True, dtype=self.dtype).eval().to(self.device)
        elif key == 'qwen':
            script = self.snapshot / 'scripts' / 'qwen3_vl_embedding.py'
            spec = importlib.util.spec_from_file_location('_local_qwen3_vl_embedding', script)
            module = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = module
            spec.loader.exec_module(module)


            handler = _RaisePreprocessError(level=logging.ERROR)
            module.logger.addHandler(handler)
            self.model = module.Qwen3VLEmbedder(str(self.snapshot), dtype=self.dtype,
                                                attn_implementation='sdpa', local_files_only=True,
                                                max_pixels=qwen_max_pixels)
            if qwen_patch_proj == 'linear':
                linearize_qwen_patch_projection(self.model.model)
        elif key == 'mobileclip2':
            import open_clip
            from timm.utils.model import reparameterize_model

            model, _, self.processor = open_clip.create_model_and_transforms(
                'MobileCLIP2-S0', pretrained=str(self.snapshot / 'mobileclip2_s0.pt'),
                image_mean=(0, 0, 0), image_std=(1, 1, 1))
            self.model = reparameterize_model(model.eval()).eval().to(self.device)
            self.tokenizer = open_clip.get_tokenizer('MobileCLIP2-S0')

    def _normalize(self, values, n):
        torch = self.torch
        values = values.float()
        if values.shape != (n, self.dimension):
            raise RuntimeError(f'{self.key}: unexpected embedding shape {values.shape}')
        if not torch.isfinite(values).all() or (values.norm(dim=-1) == 0).any():
            raise RuntimeError(f'{self.key}: invalid embedding')
        return torch.nn.functional.normalize(values, dim=-1).cpu().numpy()

    def _qwen(self, items):
        from torch.nn.attention import SDPBackend, sdpa_kernel

        context = sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]) if self.qwen_sdpa == 'no-cudnn' else nullcontext()
        with context:
            return self._normalize(self.model.process(items, normalize=False), len(items))

    def encode_images(self, images):
        torch = self.torch
        with torch.inference_mode():
            if self.key == 'qwen':
                return self._qwen([{'image': image} for image in images])
            with torch.autocast('cuda', dtype=self.dtype):
                if self.key == 'siglip2':
                    inputs = self.processor.image_processor(images=images, max_num_patches=self.max_num_patches,
                                                            return_tensors='pt').to(self.device)
                    result = self.model.get_image_features(**inputs)
                else:
                    inputs = torch.stack([self.processor(image) for image in images]).to(self.device)
                    result = self.model.encode_image(inputs)
            return self._normalize(result, len(images))

    def encode_texts(self, texts):
        torch = self.torch
        with torch.inference_mode():
            if self.key == 'qwen':
                return self._qwen([{'text': text} for text in texts])
            with torch.autocast('cuda', dtype=self.dtype):
                if self.key == 'siglip2':
                    inputs = self.processor.tokenizer(texts, padding='max_length', truncation=True,
                                                      max_length=64, return_tensors='pt').to(self.device)
                    result = self.model.get_text_features(**inputs)
                else:
                    result = self.model.encode_text(self.tokenizer(texts).to(self.device))
            return self._normalize(result, len(texts))

    def encode_combined(self, images, texts, text_weight=0.5):
        if len(images) != len(texts) or not 0 <= text_weight <= 1:
            raise ValueError('Invalid paired queries or text_weight')
        if self.key == 'qwen':
            if text_weight != 0.5:
                raise ValueError('Qwen uses native multimodal input, not a weighted vector sum')
            with self.torch.inference_mode():
                return self._qwen([{'image': image, 'text': text} for image, text in zip(images, texts)])
        import numpy as np

        result = (1 - text_weight) * self.encode_images(images) + text_weight * self.encode_texts(texts)
        norms = np.linalg.norm(result, axis=1, keepdims=True)
        if (norms == 0).any():
            raise RuntimeError('Zero combined embedding')
        return result / norms
