# Weight manifest

All sizes are in bytes. SHA-256 hashes allow verification after transfer.
The binary files are intentionally excluded from the Git repository. Download
them from the project's external weight host and place them in `weights/` and
`pretrain/` using the filenames below.

| File | Task / role | Source experiment | Size | SHA-256 |
|---|---|---:|---:|---|
| `weights/crowdai_r50.pth` | CrowdAI polygons | `uvm_v2_r50_1224/checkpoint_best_regular.pth` | 584920748 | `3eea10bda852b8de780bffa9ec1fe858ac0a849b9dcecd98b982392a84741a5c` |
| `weights/challenge_r50.pth` | challenge vectors | `uvm_v2_r50_challenge/checkpoint_best_regular.pth` | 581748536 | `3358590394e0e3942ebc2ca9e293d1c28ce565d3429376ed4b5ae710bad60555` |
| `weights/multi_vector_r50.pth` | multi-class vectors | `uvm_v2_r50_multi_vector_0329/checkpoint_best_regular.pth` | 581801208 | `1f29e44e5647a101dd54449b434dc1fa4097d8a992fe30def6f94040fc042ee3` |
| `weights/scenecad_r50.pth` | SceneCAD | `uvm_v2_r50_scenecad/checkpoint.pth` | 1023771603 | `606e96eafc93d69bfd7ddf5849909bc48d10c22719f0384f9d04ce431fa04e51` |
| `weights/stru3d_r50.pth` | Structured3D | `uvm_v2_r50_stru3d_0326/checkpoint_best_regular.pth` | 711290532 | `fb22d87ee4d0eb97bf1fd74b5f58b7e374f126c75acb0bc08b8ad82df9ec8175` |
| `weights/topo_boundary_r50.pth` | topological boundary | `uvm_v2_r50_topo_boundary_0302/checkpoint_best_regular.pth` | 506113336 | `282761498e156245f4085baea938c3cca5583bab9155605a3a4eb7c5439ec561` |
| `weights/wireframe_r50.pth` | wireframe | `uvm_v2_r50_wireframe_0223/checkpoint_best_regular.pth` | 588453999 | `7718f06815a0883186537ec37fbcb79a5a90f823ccd4010e32f266b48c60ef94` |
| `pretrain/DINO_checkpoint0033_4scale.pth` | ResNet-50 initialization | project pretraining directory | 561774217 | `dca4f546e27803b2b6670b24c4f1de7805d747ff3d55b6b09e9dda72e4bb941b` |

Verify all files from the repository root with:

```bash
sha256sum -c checksums.sha256
```
