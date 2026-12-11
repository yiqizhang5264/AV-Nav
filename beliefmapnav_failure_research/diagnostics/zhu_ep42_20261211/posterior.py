"""One full-resolution posterior step from the published BayesianNBV GP implementation.

Run with PYTHONPATH pointing to the pinned upstream repository. The grid Fourier
evaluation and batch trilinear interpolation below are algebraic accelerations;
we check against the upstream evaluators on the full frequency lattice.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from skimage.measure import marching_cubes

from bayesian_nbv.gp_torch.kernels import Matern32Kernel
from bayesian_nbv.spsr_torch import gp
from bayesian_nbv.spsr_torch.utils import RegularGridInterpolator, trunc_Zd


def tensor_grid_sum(real, sine, transform):
    coeff = torch.complex(real, -sine).reshape(101, 101, 101)
    c = torch.einsum("ai,ijk->ajk", transform, coeff)
    c = torch.einsum("bj,ajk->abk", transform, c)
    return torch.einsum("ck,abk->abc", transform, c).real.contiguous()


def lookup_coord(v, axis):
    v = (v + torch.pi) % (2 * torch.pi) - torch.pi
    hi = torch.searchsorted(axis, v.contiguous(), right=True).clamp(1,len(axis)-1)
    lo = hi - 1
    frac = (v-axis[lo])/(axis[hi]-axis[lo])
    return ((lo.float()+frac)*2/(len(axis)-1))-1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("case",type=Path)
    parser.add_argument("--device",default="cuda:0")
    args=parser.parse_args()
    root=args.case
    if (root/"posterior_metadata.json").exists():
        raise FileExistsError(root/"posterior_metadata.json")
    t0=time.monotonic()
    dev=torch.device(args.device)
    torch.cuda.set_per_process_memory_fraction(0.40,dev)
    torch.backends.cuda.matmul.allow_tf32=False
    spectral_idx=trunc_Zd(50).to(dev)
    k=Matern32Kernel(0.005,0.2,3).to(dev)
    ev=k.spectral_density(spectral_idx).sqrt()
    ef=gp.f_eigenvalues_from_v_eigenvalues(spectral_idx,ev)
    ng=len(spectral_idx)
    axis=torch.linspace(-1.75,1.75,100,device=dev)
    interp_axis=torch.linspace(-1,1,50,device=dev)**5*torch.pi
    freq=torch.arange(-50,51,device=dev)
    def transfer(grid_axis):
        return torch.polar(torch.ones((len(grid_axis),101),device=dev), grid_axis[:,None]*freq)
    t_grid=transfer(axis)
    t_table=transfer(interp_axis)
    xgrid=torch.stack(torch.meshgrid(axis,axis,axis,indexing="ij"),-1).reshape(-1,3)
    with np.load(root/"input.npz") as dat:
        x=torch.from_numpy(dat["points"]).to(dev)
        v=torch.from_numpy(dat["normals"]).to(dev)
    print(f"data={len(x)} spectral_modes={ng} grid={len(xgrid)}",flush=True)
    # Cross covariance from the official finite Fourier series; the tabulation
    # locations and fifth-power spacing are the same as setup_spsr in BaseRunner.
    f2=ev.square()/spectral_idx.square().sum(1).clamp_min(1)
    table=torch.stack([tensor_grid_sum(torch.zeros_like(f2), f2*spectral_idx[:,j], t_table)
                       for j in range(3)],dim=-1)
    tab=torch.stack(torch.meshgrid(interp_axis,interp_axis,interp_axis,indexing="ij"),-1)
    chk=[(28,26,30),(47,11,29),(25,26,35)]
    q=torch.stack([tab[a,b,c] for a,b,c in chk])
    ref=gp.poisson_cross_covariances_vectorized(q,spectral_idx,ev)
    tab_error=float((ref-torch.stack([table[a,b,c] for a,b,c in chk])).abs().max())
    assert torch.allclose(ref,torch.stack([table[a,b,c] for a,b,c in chk]),atol=2e-7,rtol=2e-4)
    reg=RegularGridInterpolator([interp_axis]*3,table).to(dev)
    # Originally the 16 precomputed draws use seed 32, and the online residual
    # uses a separately drawn xi. Preserve this distinction of the release.
    rng=torch.Generator(device=dev).manual_seed(32)
    xi=torch.randn((16,3,ng,2),device=dev,generator=rng)
    gamma=gp.f_gamma_from_v_xi(xi,spectral_idx,ef)
    del xi
    prior=torch.stack([tensor_grid_sum(ef*g[:,0],ef*g[:,1],t_grid).reshape(-1) for g in gamma])
    ids=[132,414263,834571]
    ref=gp.evaluate_karhunen_loeve_sample_vectorized(xgrid[ids],spectral_idx,ef,gamma[:2])
    prior_err=float((prior[:2,ids].T-ref).abs().max())
    assert torch.allclose(prior[:2,ids].T,ref,atol=5e-6,rtol=5e-4)
    print(f"grid prior and covariance checks={prior_err:g},{tab_error:g}",flush=True)
    # Unique source observation without artificial scan noise. The published
    # likelihood scale remains 0.01. No simulator instance IDs are used.
    rng=torch.Generator(device=dev).manual_seed(0)
    xi=torch.randn((16,3,ng,2),device=dev,generator=rng)
    gamma=gp.f_gamma_from_v_xi(xi,spectral_idx,ef)
    orig_eval=gp.evaluate_karhunen_loeve_sample_vectorized
    full_cos=(xi[...,0]*ev).reshape(-1,ng).T.contiguous()
    full_sin=(xi[...,1]*ev).reshape(-1,ng).T.contiguous()
    def eval_v(points,vecs,vals,random_coef):
        dot=points @ vecs.T
        val=torch.cos(dot) @ full_cos + torch.sin(dot) @ full_sin
        return val.reshape(len(points),16,3)
    ref=orig_eval(x[:2],spectral_idx,ev,xi[:2])
    v0=eval_v(x[:2],spectral_idx,ev,xi)[:,:2]
    v_err=float((v0-ref).abs().max())
    assert torch.allclose(v0,ref,atol=8e-5,rtol=5e-4)
    gp.evaluate_karhunen_loeve_sample_vectorized=eval_v
    def kfv(x1,x2):
        return reg(((x1-x2+torch.pi)%(2*torch.pi)-torch.pi).reshape(-1,3))
    # Compute the iso-level as the original mean over the first scan, using one
    # shared factorization and chunks to avoid quadratic GPU scene allocations.
    chol=torch.linalg.cholesky(k(x,x)+0.01**2*torch.eye(len(x),device=dev))
    a=torch.cholesky_solve(v,chol)
    means=[]
    for part in x.split(80):
        vals=kfv(part[:,None,:],x[None,:,:]).reshape(len(part),len(x),3)
        means.append(torch.einsum("bnd,nd->b",vals,a))
    iso=torch.cat(means).mean()
    # Reuse regular grid axis coordinates across all 100^3 query evaluations.
    # torch.grid_sample is the same trilinear backend as upstream.
    coord_tabs=[lookup_coord(axis[:,None]-x[None,:,j],interp_axis) for j in range(3)]
    packed=table.permute(3,0,1,2).unsqueeze(0).contiguous()
    def fast_update(query,data,kernel,alpha):
        index=torch.round((query+1.75)*(99/3.5)).long().T
        coords=torch.stack([coord_tabs[j][index[j]] for j in [2,1,0]],dim=-1)
        values=F.grid_sample(packed,coords[None,None,...],mode="bilinear",
                             align_corners=True,padding_mode="border")[0,:,0]
        return (values.permute(1,2,0).reshape(len(query),-1) @ alpha.reshape(len(alpha),-1).T).T
    toy=torch.randn(2,len(x),3,device=dev,generator=rng)
    ref=gp.kfv_update_batch(xgrid[ids],x,kfv,toy)
    vals=fast_update(xgrid[ids],x,kfv,toy)
    update_err=float((vals-ref).abs().max())
    assert torch.allclose(vals,ref,atol=1e-5,rtol=5e-4)
    gp.kfv_update_batch=fast_update
    print(f"conditioning {len(x)} surface points, noise=.01, iso={float(iso):g}",flush=True)
    posterior=gp.sample_pathwise_conditioning(
        xgrid,x,v,k,kfv,0.01,xi,gamma,spectral_idx,ev,spectral_idx,ef,
        bs_v=64,bs_kfv=1200,bs_f=128,precompute_f=prior)
    values=(iso-posterior).reshape(16,100,100,100).cpu().numpy()
    assert np.isfinite(values).all()
    np.save(root/"zero_fields.npy",values)
    meshes=[]
    for i,field in enumerate(values):
        verts,faces,_,_=marching_cubes(field,level=0,spacing=[3.5/99]*3,method="lorensen")
        verts=(verts-1.75).astype("f4")
        fn=root/f"mesh_{i:02d}.npz"
        np.savez_compressed(fn,verts=verts,faces=faces.astype("i4"))
        meshes.append(dict(file=fn.name,verts=len(verts),faces=len(faces),
                           sha256=hashlib.sha256(fn.read_bytes()).hexdigest()))
    info=dict(upstream="31dd1fe04920b6c51f56d0347e93894bf37bc8fc",torch=torch.__version__,
              gpu=torch.cuda.get_device_name(dev),max_allocated=torch.cuda.max_memory_allocated(dev),
              seconds=time.monotonic()-t0,n_scan=len(x),s=16,grid=100,grid_radius=3.5,
              lattice_L=50,noise=0.01,variance=0.2,lengthscale=0.005,prior_seed=32,xi_seed=0,
              iso_level=float(iso),interpolation_density=50,cross_cov_maxerr=tab_error,
              prior_maxerr=prior_err,v_prior_maxerr=v_err,update_maxerr=update_err,meshes=meshes,
              marching_cubes="skimage lorensen on upstream XYZ scalar grid; separate from optional gpytoolbox extractor")
    (root/"posterior_metadata.json").write_text(json.dumps(info,indent=2))
    print(json.dumps({k:w for k,w in info.items() if k!="meshes"}),flush=True)


if __name__=="__main__":
    with torch.no_grad():
        main()
