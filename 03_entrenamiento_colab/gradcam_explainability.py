"""
Módulo reutilizable de explicabilidad visual Grad-CAM (Etapas 3 y 4).

Implementa la extracción de mapas de activación de clase (Grad-CAM) mediante
`pytorch-grad-cam` con detección automática de la capa convolucional objetivo
para arquitecturas `timm` (`resnet50` -> `model.layer4[-1]`,
`efficientnet_b0` -> `model.conv_head`), así como utilidades para:
  1. Guardar pares PNG ligeros (`224x224` optimizados) para la app Streamlit.
  2. Generar figuras comparativas de alta resolución (300 DPI) para el reporte
     técnico LaTeX (ejemplos de EuroSAT bien clasificados + confusiones, y
     paneles bitemporales 2018 vs. 2025 de Tlaxcala).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms

from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def get_target_layers(model: nn.Module, model_name: str) -> List[nn.Module]:
    """
    Devuelve la capa convolucional objetivo para Grad-CAM según la arquitectura.

    Soporta automáticamente:
      - `resnet50`: `[model.layer4[-1]]`
      - `efficientnet_b0`: `[model.conv_head]`
      - Fallback genérico para otras arquitecturas `timm`.
    """
    name = model_name.lower().strip()
    if "resnet" in name and hasattr(model, "layer4"):
        return [model.layer4[-1]]
    if "efficientnet" in name and hasattr(model, "conv_head"):
        return [model.conv_head]

    # Fallback genérico seguro
    if hasattr(model, "conv_head"):
        return [model.conv_head]
    if hasattr(model, "layer4"):
        return [model.layer4[-1]]

    last_conv: Optional[nn.Module] = None
    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            last_conv = module
    if last_conv is None:
        raise ValueError(
            f"No se pudo detectar una capa convolucional objetivo para '{model_name}'."
        )
    return [last_conv]


def _to_pil_rgb(image: Union[str, Path, Image.Image, np.ndarray]) -> Image.Image:
    """Convierte ruta, PIL.Image o ndarray uint8/float a PIL.Image en RGB."""
    if isinstance(image, (str, Path)):
        return Image.open(image).convert("RGB")
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, np.ndarray):
        arr = image
        if arr.dtype != np.uint8:
            arr = np.clip(arr * 255.0 if arr.max() <= 1.0 else arr, 0, 255).astype(np.uint8)
        return Image.fromarray(arr).convert("RGB")
    raise TypeError(f"Tipo de imagen no soportado para Grad-CAM: {type(image)}")


def build_eval_transform(image_size: int = 224) -> transforms.Compose:
    """Transformación determinista de evaluación alineada con ImageNet."""
    return transforms.Compose(
        [
            transforms.Resize(
                (image_size, image_size),
                interpolation=transforms.InterpolationMode.BILINEAR,
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


class GradCAMExplainer:
    """
    Envoltorio reutilizable sobre `pytorch_grad_cam.GradCAM` que gestiona el
    ciclo de vida de hooks de PyTorch para inferencia por lote sin fugas de memoria.
    """

    def __init__(
        self,
        model: nn.Module,
        model_name: str,
        device: Union[str, torch.device] = "cuda",
        image_size: int = 224,
    ) -> None:
        self.model = model.eval()
        self.model_name = model_name
        self.device = torch.device(device)
        self.image_size = image_size
        self.target_layers = get_target_layers(self.model, model_name)
        self.transform = build_eval_transform(image_size=image_size)
        self._cam = GradCAM(model=self.model, target_layers=self.target_layers)

    def close(self) -> None:
        """Libera los hooks registrados por `pytorch-grad-cam`."""
        if hasattr(self, "_cam") and self._cam is not None:
            if hasattr(self._cam, "activations_and_grads") and self._cam.activations_and_grads is not None:
                self._cam.activations_and_grads.release()
            self._cam = None

    def __enter__(self) -> "GradCAMExplainer":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def explain(
        self,
        image: Union[str, Path, Image.Image, np.ndarray],
        target_class_idx: Optional[int] = None,
        image_weight: float = 0.55,
    ) -> Dict[str, object]:
        """
        Calcula predicción Softmax y superposición Grad-CAM sobre la imagen RGB.

        Retorna un diccionario con:
          - `rgb_uint8`: imagen redimensionada `(H, W, 3)` uint8.
          - `cam_overlay_uint8`: superposición Grad-CAM `(H, W, 3)` uint8.
          - `grayscale_cam`: mapa de calor normalizado `(H, W)` float32 en `[0, 1]`.
          - `pred_idx`: índice de clase predicha (argmax).
          - `target_idx`: índice de clase explicado por Grad-CAM.
          - `confidence`: probabilidad Softmax de `pred_idx`.
          - `probs`: vector NumPy de probabilidades Softmax de longitud `num_classes`.
        """
        pil_img = _to_pil_rgb(image)
        pil_resized = pil_img.resize(
            (self.image_size, self.image_size), resample=Image.BILINEAR
        )
        rgb_uint8 = np.asarray(pil_resized, dtype=np.uint8)
        rgb_float = rgb_uint8.astype(np.float32) / 255.0

        input_tensor = self.transform(pil_img).unsqueeze(0).to(self.device)

        # Paso 1: Probabilidades Softmax sin gradiente
        with torch.no_grad():
            logits = self.model(input_tensor)
            probs = F.softmax(logits, dim=1).squeeze(0).detach().cpu().numpy()
            pred_idx = int(np.argmax(probs))
            confidence = float(probs[pred_idx])

        explain_idx = pred_idx if target_class_idx is None else int(target_class_idx)
        targets = [ClassifierOutputTarget(explain_idx)]

        # Paso 2: Grad-CAM con gradientes habilitados (en float32 estable)
        with torch.enable_grad():
            grayscale_cam = self._cam(input_tensor=input_tensor, targets=targets)[0]

        grayscale_cam = np.clip(grayscale_cam, 0.0, 1.0).astype(np.float32)
        cam_overlay = show_cam_on_image(
            rgb_float,
            grayscale_cam,
            use_rgb=True,
            image_weight=image_weight,
        )

        return {
            "rgb_uint8": rgb_uint8,
            "cam_overlay_uint8": cam_overlay,
            "grayscale_cam": grayscale_cam,
            "pred_idx": pred_idx,
            "target_idx": explain_idx,
            "confidence": confidence,
            "probs": probs,
        }

    def save_lightweight_pair(
        self,
        image: Union[str, Path, Image.Image, np.ndarray],
        out_orig_path: Union[str, Path],
        out_cam_path: Union[str, Path],
        target_class_idx: Optional[int] = None,
        image_weight: float = 0.55,
    ) -> Dict[str, object]:
        """
        Genera y guarda el par PNG ligero (`224x224` optimizado) para Streamlit:
        imagen original redimensionada y superposición Grad-CAM.
        """
        res = self.explain(
            image=image,
            target_class_idx=target_class_idx,
            image_weight=image_weight,
        )
        orig_p = Path(out_orig_path)
        cam_p = Path(out_cam_path)
        orig_p.parent.mkdir(parents=True, exist_ok=True)
        cam_p.parent.mkdir(parents=True, exist_ok=True)

        Image.fromarray(res["rgb_uint8"]).save(
            orig_p, format="PNG", optimize=True, compress_level=9
        )
        Image.fromarray(res["cam_overlay_uint8"]).save(
            cam_p, format="PNG", optimize=True, compress_level=9
        )
        return res


def compute_gradcam_overlay(
    model: nn.Module,
    model_name: str,
    image: Union[str, Path, Image.Image, np.ndarray],
    device: Union[str, torch.device] = "cuda",
    target_class_idx: Optional[int] = None,
    image_size: int = 224,
    image_weight: float = 0.55,
) -> Dict[str, object]:
    """Función de conveniencia de un solo uso para calcular Grad-CAM sobre una imagen."""
    with GradCAMExplainer(
        model=model, model_name=model_name, device=device, image_size=image_size
    ) as explainer:
        return explainer.explain(
            image=image,
            target_class_idx=target_class_idx,
            image_weight=image_weight,
        )


def save_eurosat_gradcam_grid(
    correct_items: Sequence[Dict[str, object]],
    error_items: Sequence[Dict[str, object]],
    model_name: str,
    out_path: Union[str, Path],
    dpi: int = 300,
) -> Path:
    """
    Genera la figura comparativa en alta resolución (`gradcam_eurosat_ejemplos.png`)
    con:
      - Fila superior (A): Ejemplos correctamente clasificados (RGB + Grad-CAM).
      - Fila inferior (B): Casos de confusión en Test (RGB + Grad-CAM).

    Cada elemento de `correct_items` y `error_items` debe contener:
      `rgb_uint8`, `cam_overlay_uint8`, `true_label`, `pred_label`, `confidence`, `image_id`.
    """
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    n_cols = max(len(correct_items), len(error_items), 1)
    fig, axes = plt.subplots(
        4,
        n_cols,
        figsize=(3.1 * n_cols, 11.4),
        gridspec_kw={"height_ratios": [1, 1, 1, 1], "hspace": 0.38, "wspace": 0.14},
    )
    if n_cols == 1:
        axes = np.expand_dims(axes, axis=1)

    fig.suptitle(
        f"Explicabilidad Visual Grad-CAM en EuroSAT Test — Modelo Ganador: {model_name}",
        fontsize=14,
        fontweight="bold",
        y=0.985,
    )

    # Bloque superior: Aciertos (filas 0 = RGB, 1 = Grad-CAM)
    for col in range(n_cols):
        ax_rgb = axes[0, col]
        ax_cam = axes[1, col]
        if col < len(correct_items):
            item = correct_items[col]
            ax_rgb.imshow(item["rgb_uint8"])
            ax_rgb.set_title(
                f"Real: {item['true_label']}\nPred: {item['pred_label']} ({item['confidence']*100:.1f}%)",
                fontsize=9.2,
                color="#145A32",
                fontweight="bold",
                pad=5,
            )
            ax_cam.imshow(item["cam_overlay_uint8"])
            ax_cam.set_xlabel(f"Grad-CAM | {item['image_id']}", fontsize=8.3, color="#2C3E50")
            for sp in ax_rgb.spines.values():
                sp.set_edgecolor("#1E8449")
                sp.set_linewidth(1.5)
        else:
            ax_rgb.axis("off")
            ax_cam.axis("off")
        ax_rgb.set_xticks([])
        ax_rgb.set_yticks([])
        ax_cam.set_xticks([])
        ax_cam.set_yticks([])

    axes[0, 0].set_ylabel("Aciertos\n(RGB)", fontsize=10, fontweight="bold", color="#145A32")
    axes[1, 0].set_ylabel("Aciertos\n(Grad-CAM)", fontsize=10, fontweight="bold", color="#145A32")

    # Bloque inferior: Confusiones (filas 2 = RGB, 3 = Grad-CAM)
    for col in range(n_cols):
        ax_rgb = axes[2, col]
        ax_cam = axes[3, col]
        if col < len(error_items):
            item = error_items[col]
            ax_rgb.imshow(item["rgb_uint8"])
            ax_rgb.set_title(
                f"Real: {item['true_label']}\nPred: {item['pred_label']} ({item['confidence']*100:.1f}%)",
                fontsize=9.2,
                color="#922B21",
                fontweight="bold",
                pad=5,
            )
            ax_cam.imshow(item["cam_overlay_uint8"])
            ax_cam.set_xlabel(f"Grad-CAM | {item['image_id']}", fontsize=8.3, color="#2C3E50")
            for sp in ax_rgb.spines.values():
                sp.set_edgecolor("#C0392B")
                sp.set_linewidth(1.5)
        else:
            ax_rgb.axis("off")
            ax_cam.axis("off")
        ax_rgb.set_xticks([])
        ax_rgb.set_yticks([])
        ax_cam.set_xticks([])
        ax_cam.set_yticks([])

    axes[2, 0].set_ylabel("Confusiones\n(RGB)", fontsize=10, fontweight="bold", color="#922B21")
    axes[3, 0].set_ylabel("Confusiones\n(Grad-CAM)", fontsize=10, fontweight="bold", color="#922B21")

    fig.subplots_adjust(top=0.92, bottom=0.04, left=0.07, right=0.98)
    fig.savefig(out_file, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_file


def save_bitemporal_gradcam_panel(
    cases: Sequence[Dict[str, object]],
    model_name: str,
    out_path: Union[str, Path],
    dpi: int = 300,
) -> Path:
    """
    Genera el panel bitemporal de alta resolución (`cambios_ejemplos_gradcam_tlaxcala.png`):
    cada fila representa una celda `tile_id` de Tlaxcala con 4 columnas:
      [1] RGB 2018 | [2] Grad-CAM 2018 | [3] RGB 2025 | [4] Grad-CAM 2025.

    Cada dict en `cases` debe incluir:
      `tile_id`, `centroid_lat`, `centroid_lon`, `categoria_cambio`,
      `clase_2018`, `macro_clase_2018`, `conf_2018`,
      `clase_2025`, `macro_clase_2025`, `conf_2025`,
      `orig_2018`, `cam_2018`, `orig_2025`, `cam_2025` (arrays uint8 o rutas PNG).
    """
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    n_rows = max(len(cases), 1)
    fig, axes = plt.subplots(
        n_rows,
        4,
        figsize=(13.6, 3.35 * n_rows + 0.9),
        gridspec_kw={"wspace": 0.12, "hspace": 0.35},
    )
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    col_headers = [
        "Sentinel-2 RGB (2018)",
        "Grad-CAM (2018)",
        "Sentinel-2 RGB (2025)",
        "Grad-CAM (2025)",
    ]
    cat_colors = {
        "Perdida_Forestal": "#C0392B",
        "Expansion_Urbana_Industrial": "#D35400",
        "Recuperacion_Forestal": "#1E8449",
        "Sin_Cambio_Macro": "#2874A6",
        "Otra_Transicion": "#7D3C98",
    }

    for r_idx, case in enumerate(cases):
        imgs = [
            np.asarray(_to_pil_rgb(case["orig_2018"])),
            np.asarray(_to_pil_rgb(case["cam_2018"])),
            np.asarray(_to_pil_rgb(case["orig_2025"])),
            np.asarray(_to_pil_rgb(case["cam_2025"])),
        ]
        cat = str(case["categoria_cambio"])
        accent = cat_colors.get(cat, "#34495E")

        for c_idx, img in enumerate(imgs):
            ax = axes[r_idx, c_idx]
            ax.imshow(img)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor(accent if c_idx in (0, 2) else "#BDC3C7")
                sp.set_linewidth(1.6 if c_idx in (0, 2) else 1.0)
            if r_idx == 0:
                ax.set_title(col_headers[c_idx], fontsize=11, fontweight="bold", pad=8)

        axes[r_idx, 0].set_ylabel(
            f"{case['tile_id']}\n({case['centroid_lat']:.4f}, {case['centroid_lon']:.4f})\n{cat}",
            fontsize=9.0,
            fontweight="bold",
            color=accent,
            labelpad=8,
        )
        axes[r_idx, 0].set_xlabel(
            f"2018: {case['clase_2018']} [{case['macro_clase_2018']}] ({case['conf_2018']*100:.1f}%)",
            fontsize=8.4,
            color="#2C3E50",
        )
        axes[r_idx, 2].set_xlabel(
            f"2025: {case['clase_2025']} [{case['macro_clase_2025']}] ({case['conf_2025']*100:.1f}%)",
            fontsize=8.4,
            color="#2C3E50",
        )
        conf_joint = min(float(case["conf_2018"]), float(case["conf_2025"]))
        axes[r_idx, 3].set_xlabel(
            f"Confianza conjunta: {conf_joint*100:.1f}%",
            fontsize=8.4,
            fontweight="bold",
            color=accent,
        )

    fig.suptitle(
        f"Detección Bitemporal de Cambios Territoriales en Tlaxcala (2018 vs. 2025) — Grad-CAM ({model_name})",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )
    fig.subplots_adjust(top=0.93, bottom=0.05, left=0.11, right=0.98)
    fig.savefig(out_file, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_file
