"""Compare concatenated first-step gradients against m=1, without timing."""
import csv
import torch
import scripts.run as run
from scripts.policy import read, LENGTHS
from scripts.corpus import corpus


def gradient(x, micro, mode):
    run.model.zero_grad(set_to_none=True)
    loss = run.backward(x, micro, mode)
    g = torch.cat([p.grad.flatten() for p in run.model.parameters()])
    return loss.item(), g


def main():
    torch.manual_seed(42)
    torch.cuda.set_per_process_memory_fraction(.875)
    run.model = run.Decoder().cuda()
    run.words = torch.tensor(corpus())
    groups = read()
    with open('data/gradients.csv', 'w', newline='') as out:
        w = csv.writer(out)
        w.writerow(['length','micro','mode','loss','abs_loss_diff','cosine','rel_l2'])
        for length in LENGTHS:
            x = run.batch('valid', 0, length)[0]
            ref_loss, ref = gradient(x, 1, 'off')
            host = ref.cpu()
            del ref
            for (phase, l, key), rows in sorted(groups.items()):
                if phase != 'valid' or l != length or not all(r['status']=='ok' for r in rows):
                    continue
                loss, g = gradient(x, *key)
                ref = host.cuda()
                c = torch.nn.functional.cosine_similarity(g, ref, dim=0).item()
                d = ((g-ref).norm()/ref.norm()).item()
                w.writerow([l,*key,loss,abs(loss-ref_loss),c,d])
                out.flush()
                del ref, g
            print(length, 'done')


if __name__ == '__main__':
    main()
