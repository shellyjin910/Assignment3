# inference.py
from io import BytesIO
import base64
import torch
from torchvision.utils import make_grid
from models import Generator

class GANService:
    def __init__(self, ckpt_path: str, z_dim: int = 100, device: str | None = None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.z_dim = z_dim
        self.G = Generator(z_dim).to(self.device).eval()
        state = torch.load(ckpt_path, map_location=self.device)
        self.G.load_state_dict(state)

    @torch.inference_mode()
    def sample_grid_b64(self, n: int = 16, seed: int | None = None, nrow: int | None = None) -> str:
        """
        Generate n 28x28 figures and make them into grid.
        """
        if seed is not None:
            torch.manual_seed(seed)
            if self.device.type == "cuda":
                torch.cuda.manual_seed_all(seed)

        z = torch.randn(n, self.z_dim, device=self.device)
        imgs = self.G(z).cpu()
        grid = make_grid(imgs, nrow=nrow or int(n**0.5), normalize=True, value_range=(-1, 1))
        # PNG bytes
        from torchvision.transforms.functional import to_pil_image
        pil = to_pil_image(grid)
        buf = BytesIO()
        pil.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
        return f"data:image/png;base64,{b64}"
