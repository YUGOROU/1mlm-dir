import torch

from lab import recurrence as R, joint as J, language as L, protocol as P
from lab.train_joint import stack
from lab.train_recurrence import features,delta
from lab.decode_spoken import Cache


def setup():
    torch.manual_seed(37)
    net=J.JapaneseLM().eval()
    callers=[J.talk_prompt([[],P.frame(1,1,0,19,P.SUGGEST),[818,837]]),
             J.talk_prompt([[800],[805,809],[809]])]
    labels=[P.frame(1,1,0,20,P.SUGGEST)+[805,J.END],P.plan([1,15,28])+[809,818,J.END]]
    egs=list(zip(callers,labels))
    return net,egs


def test_no_future_alias_and_binary_identity():
    net,egs=setup()
    x,y,t=stack(egs,"cpu")
    f=features(net,x,y,t)
    with torch.no_grad():
        p=net(x)
        for where in ["plan","chat"]:
            for dim in [1,112,224]:
                w=torch.randn(dim)*.13
                net.recurrence=R.Recurrence(w,where)
                q=net(x)
                torch.testing.assert_close(q.sum(-1),torch.ones_like(y,dtype=torch.float))
                actual=-q.gather(-1,y[...,None]).squeeze(-1)[t].double().log()
                theta=f["x"][:,:dim]@w if dim>1 else w
                change=delta(f["offset"],f["hit"],theta)
                if where=="plan":
                    change=change*f["plan"]
                torch.testing.assert_close(actual,f["original"]+change,atol=3e-6,rtol=1e-5)
                for length in (6,10,14,x.size(1)-1):
                    latest=net(x[:,:length],last=True)
                    torch.testing.assert_close(q[:,length-1],latest[:,0],atol=1e-6,rtol=1e-4)
                assert (q[:,:2]==p[:,:2]).all()


def test_cache_after_prior_is_reevaluated():
    net,egs=setup()
    net.recurrence=R.Recurrence(torch.randn(224)*.3,"plan")
    state=Cache(net)
    visible=[]
    for ctx,label in egs:
        visible.append(ctx)
    for i in range(7):
        width=max(map(len,visible))
        if i==0:
            new=torch.tensor([[L.PAD]*(width-len(x))+x for x in visible])
        else:
            new=torch.tensor([[label[i-1]] for ctx,label in egs])
            for k,row in enumerate(visible):
                row.append(int(new[k,0]))
        p=state.advance(new)
        for k,ctx in enumerate(visible):
            torch.testing.assert_close(p[k],net(torch.tensor([ctx]),last=True)[0,0],atol=2e-6,rtol=2.e-4)
