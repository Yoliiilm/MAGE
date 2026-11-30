import sys,json,copy,os
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT/'source'))
from PRAGA.model_expert_enhanced import GraphAttentionLayer
torch.manual_seed(8)
adj=torch.tensor([[1.,-4.,0.,0.],[0.,0.,0.,0.],[-2.,-1.,-3.,-1.],[0.,0.,0.,0.]])
spatial=torch.tensor([[0.,1.,0.,0.],[1.,0.,1.,0.],[0.,1.,0.,1.],[0.,0.,0.,0.]])
support,empty,isolated=GraphAttentionLayer.effective_support(adj,spatial)
assert torch.equal(support[0],adj[0]>0)
assert torch.equal(support[1],spatial[1]>0) and torch.equal(support[2],spatial[2]>0)
assert support[3].sum()==1 and support[3,3]
assert int(empty.sum())==3 and int(isolated.sum())==1
full=GraphAttentionLayer(3,2,dropout=0,chunk_size=20);chunk=copy.deepcopy(full);chunk.chunk_size=2
full.eval();chunk.eval();full.record_attention=chunk.record_attention=True
os.environ['MAGE_INTERPRET_EXPORT']=str(ROOT/'test_export')
x=torch.randn(4,3,requires_grad=True);y=x.detach().clone().requires_grad_(True)
out=full(x,adj,spatial);other=chunk(y,adj,spatial)
assert torch.allclose(out,other,atol=1e-6)
assert torch.isfinite(out).all() and torch.allclose(full.last_attention.sum(1),torch.ones(4))
assert torch.count_nonzero(full.last_attention[~support])==0
assert full.last_attention[3,3]==1 and full.last_attention[3,:3].sum()==0
out.square().sum().backward();other.square().sum().backward()
assert torch.allclose(x.grad,y.grad,atol=1e-5)
for a,b in zip(full.parameters(),chunk.parameters()):assert torch.allclose(a.grad,b.grad,atol=1e-5)
# A signed block with negative sum still contains an edge needing a true logit.
wh=torch.randn(4,2);signed=torch.tensor([[1.,-5.,0.,0.],[0.,0.,0.,0.],[0.,0.,0.,0.],[0.,0.,0.,0.]])
logits=chunk._compute_attention_chunked(wh,signed)
assert torch.allclose(logits[0,0],full._compute_attention_efficient(wh)[0,0])
# Ordinary nonempty rows retain the legacy dense mathematical result exactly.
positive=torch.eye(4)+torch.ones(4,4)
with torch.no_grad():
 projected=x@full.W;expected=torch.softmax(full._compute_attention_efficient(projected),dim=1)@projected
 assert torch.allclose(full(x,positive,spatial),expected,atol=1e-6)
# A single-node graph is self-only; no NaN and no added model parameters.
assert torch.isfinite(full(torch.randn(1,3),torch.zeros(1,1),torch.zeros(1,1))).all()
result=dict(status='passed',checks=['empty-row spatial fallback','isolated self-only support','nonempty support preserved','finite row sums','zero nonedge mass','full/chunk output and gradient equivalence','signed cancellation block','legacy dense valid-row equivalence','single node'])
(ROOT/'TESTS_PASSED.json').write_text(json.dumps(result,indent=2));print('REPAIR TESTS PASSED',flush=True)
