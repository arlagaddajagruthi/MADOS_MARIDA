import sys, os, time, subprocess
names = [l.strip() for l in open(sys.argv[1]) if l.strip()]
wid, nw = int(sys.argv[2]), int(sys.argv[3])
for i, n in enumerate(names):
    if i % nw != wid:
        continue
    while not os.path.exists(f'/home/claude/testdata/.part_{i // 91}_done'):
        time.sleep(10)
    subprocess.run(['python3', '-I', 'code/test_eval_worker.py', '/home/claude/testdata/MADOS',
                    '/mnt/user-data/outputs/MariNeXt/marinext/trained_models/1/marinext_1.pth', 'test_results', n], check=True)
