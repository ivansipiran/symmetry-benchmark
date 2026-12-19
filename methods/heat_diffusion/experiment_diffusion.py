import robust_laplacian
#from plyfile import PlyData
import numpy as np
import polyscope as ps
import scipy.sparse.linalg as sla
import argparse
import math
import open3d as o3d
import torch
import os
import glob
import lzma

from chamferdist import ChamferDistance

def resample_pcd(pcd, n):
    """Drop or duplicate points so that pcd has exactly n points"""
    idx = np.random.permutation(pcd.shape[0])
    if idx.shape[0] < n:
        idx = np.concatenate([idx, np.random.randint(pcd.shape[0], size = n - pcd.shape[0])])
    return pcd[idx[:n]]

#Matrix multiplication
def matmul(mats):
    out = mats[0]

    for i in range(1, len(mats)):
        out = np.matmul(out, mats[i])
    
    return out

def translate(tx, ty, tz):
    return np.array([
        [1,0,0,tx],
        [0,1,0,ty],
        [0,0,1,tz],
        [0,0,0,1]], dtype = np.float32)

def generateSymmetryTrans(normal, point):
    T = translate(-point[0], -point[1], -point[2])
    Tinv = translate(point[0], point[1], point[2])

    a = normal[0]
    b = normal[1]
    c = normal[2]

    Ref = np.array([
        [1-2*a*a,-2*a*b,-2*a*c,0],
        [-2*a*b,1-2*b*b,-2*b*c,0],
        [-2*a*c,-2*b*c,1-2*c*c,0],
        [0,0,0,1]], dtype = np.float32)


    transf = matmul([Tinv, Ref, T])

    return transf

class SymmetryPlane:
    def __init__(self, point, normal):
        
        #The plane is determined by a normal vector and a point
        self.point = point.astype(np.float32)
        self.normal = normal
        self.normal = self.normal / np.linalg.norm(self.normal)
            
    def __repr__(self):
        return np.array2string(self.normal, precision=2, separator=',')+','+ np.array2string(self.point, precision=2, separator=',')
    
    def __str__(self):
        return f"{self.normal[0]} {self.normal[1]} {self.normal[2]} {self.point[0]} {self.point[1]} {self.point[2]}"

def compute_symmetries(pointsOrig, category, name, opt):
#def compute_symmetries(pointsOrig, name, opt):
    if os.path.exists(os.path.join(opt.output_path,category, name + '.sym')):
    #if os.path.exists(os.path.join(opt.output_path, name + '.sym')):
        return

    #print(f'{category}/{name}')
    print(f'{name}')
    mi = pointsOrig.min(axis=0)
    ma = pointsOrig.max(axis=0)
    diag = np.linalg.norm(ma-mi)
    points = pointsOrig / (diag)

    mi = points.min(axis=0)
    ma = points.max(axis=0)
    diag = np.linalg.norm(ma-mi)
    #print(f'Diag:{diag}')

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd_tree = o3d.geometry.KDTreeFlann(pcd)

    # Build point cloud Laplacian
    L, M = robust_laplacian.point_cloud_laplacian(points,mollify_factor=1e-3)

    # Compute some eigenvectors
    n_eig = 10
    evals, evecs = sla.eigsh(L, n_eig, M, sigma=1e-8)

    #print(evals.shape)
    #print(evecs.shape)
    dim = 100

    #Copmpute signatures
    tmin = 4 * math.log(10) / evals[-1]
    tmax = 4 * math.log(10) / evals[1]
    times = np.geomspace(tmin, tmax, dim)
    phi2 = np.square(evecs[:,1:])
    exp = np.exp(-evals[1:,None]*times[None])
    s = np.sum(phi2[...,None]*exp[None], axis=1)
    heat_trace = np.sum(exp, axis=0)
    s = s/heat_trace[None]

    #print(s.shape)
    desc = np.sum(s, axis=1)
    #print(desc.shape)

    selected = []
    # For each point
    for i in range(points.shape[0]):
        [k, idx, _] = pcd_tree.search_knn_vector_3d(pcd.points[i], 20)
        values = desc[idx]
        if max(values) == desc[i]:
            selected.append(i)

    #Si selected tiene más de 30 puntos, quedarnos con los 30 mejores
    if len(selected) > 30:
        selected = sorted(selected, key = lambda x: desc[x], reverse=True)[:30]
        

    #print(selected)
    print(f'Selected:{len(selected)}')

    if len(selected)==0:
        return

    select = np.zeros_like(desc)
    select[selected] = 1

    dist = ChamferDistance()

    symmetries = []
    vals = []

    for i in range(len(selected)-1):
        for j in range(i+1, len(selected)):
            #There is a candidate plane between i and j
            point = (pointsOrig[selected[i],:]+pointsOrig[selected[j],:])/2
            vector = (pointsOrig[selected[i],:]-pointsOrig[selected[j],:])
            transf = generateSymmetryTrans(vector/np.linalg.norm(vector), point)
        
            ones = np.ones((1,pointsOrig.shape[0]))
            coords = np.concatenate((pointsOrig.T, ones))
            #print(f'Coords:{coords.shape}')
        
            coords = transf@coords
        
            pointsT = coords[0:3,:].T
        
            P1 = torch.unsqueeze(torch.from_numpy(pointsOrig), 0).cuda()
            P2 = torch.unsqueeze(torch.from_numpy(pointsT),0).cuda()

            dist1 = dist(P1, P2, bidirectional=True)
            val = dist1.detach().cpu().item()
            vals.append(val)

            if val < 100:
                sym = SymmetryPlane(point, vector)
                symmetries.append((sym, val))
        
    symmetriesFinal = []
    symmetriesCandidate = sorted(symmetries, key = lambda tup: tup[1])

    for sym in symmetriesCandidate:
        flag = False
        for symT in symmetriesFinal:
            if np.abs(np.dot(sym[0].normal, symT[0].normal)) > np.cos(np.radians(5)):
                flag = True
                break
        if not flag:
            symmetriesFinal.append((sym[0], 1 - sym[1]/100))

    print(f'Min:{min(vals)}')
    print(f'Final symmetries:{len(symmetriesFinal)}')

    if not os.path.exists(os.path.join(opt.output_path,category)):
        os.makedirs(os.path.join(opt.output_path,category))

    with open(os.path.join(opt.output_path,category, name + '.sym'), "w") as f:
   # with open(os.path.join(opt.output_path, name + '_res.txt'), "w") as f:
        f.write(str(len(symmetriesFinal)))
        f.write("\n")
        for sym in symmetriesFinal:
            f.write("plane ")
            f.write(str(sym[0]) + " " + str(sym[1]) + "\n")



parser = argparse.ArgumentParser()
parser.add_argument('--input_path', type=str, default='', help='')
parser.add_argument('--output_path', type=str, default='',help='')
opt = parser.parse_args()


########    Código para ejecutar sobre ShapeNet en formato .xz
L = sorted(glob.glob(opt.input_path + '/**/*.xz', recursive=True))
for file in L:
    with lzma.open(file, 'rb') as f:
            data = np.loadtxt(f)
    pointsOrig = resample_pcd(data, 10000)
    category = file.split('/')[-2]
    name = file.split('/')[-1].split('.')[0]
    compute_symmetries(pointsOrig, category, name, opt)

########    Código para ejecutar sobre ShapeNet en formato .obj
#L = sorted(glob.glob(opt.input_path + '/*.obj', recursive=True))
#print(L)
#for file in L:
#    mesh = o3d.io.read_triangle_mesh(file)
#    pcd = mesh.sample_points_uniformly(number_of_points=8192)
#    pointsOrig = np.asarray(pcd.points)
#    exp = np.mean(pointsOrig, axis=0)
#    pointsOrig = pointsOrig - exp
#    max2 = np.max(np.abs(pointsOrig))
#    pointsOrig = pointsOrig / max2
    #category = file.split('/')[-2]
#    name = file.split('/')[-1].split('.')[0]
    #compute_symmetries(pointsOrig, category, name, opt)
#    compute_symmetries(pointsOrig, name, opt)


#name = opt.input.split('/')[-1].split('.')[0]
#output = os.path.join(opt.path, name + '_res.txt')

#if os.path.exists(output):
#print(f'Skipping {name}')
#	exit()



#pointsOrig = np.loadtxt(opt.input)
#pointsOrig = resample_pcd(pointsOrig, 15000)

        


#ps.init()
#ps_cloud = ps.register_point_cloud("my cloud", pointsOrig)
#ps_cloud.add_scalar_quantity("desc", select, enabled=True)
#ps.show()
