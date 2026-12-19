import torch
from pytorch3d.structures import Meshes
from pytorch3d.renderer import TexturesVertex
from pytorch3d.io import load_objs_as_meshes
import lzma
import numpy as np

def load_mesh(mesh_path: str, device: str, texture: bool = True) -> Meshes:
    mesh = load_objs_as_meshes([mesh_path], load_textures=False, device=device)
    if texture:
        mesh.textures = TexturesVertex(verts_features=torch.ones_like(mesh.verts_packed()[None]) * 0.7)
    return mesh

def load_compressed_point_cloud(file_path: str, device: str) -> torch.Tensor:
    #extract extension
    extension = file_path.split('.')[-1]
    if extension == 'npz':
        data = np.load(file_path)
        points = torch.from_numpy(data['points']).float().to(device)
        features_pca = torch.from_numpy(data['features']).float().to(device)
    elif extension == 'xz':
        with lzma.open(file_path, 'rb') as f:
            data = np.loadtxt(f)
            points = torch.from_numpy(data).float().to(device)
            features_pca = None
    else:
        raise ValueError(f"Unsupported file extension: {extension}")

    return points, features_pca