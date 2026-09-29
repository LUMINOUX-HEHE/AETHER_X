import shutil, os
files = ["bench_cortex.py", "bench_cortex_out.txt", "bench_final.py",
         "bench_final_out.txt", "bench_out.txt", "benchmark.py",
         "compare.py", "compare_neurons.py", "margin.py"]
os.makedirs("neuronv/bench", exist_ok=True)
for f in files:
    if os.path.exists(f):
        shutil.copy2(f, "neuronv/bench/" + f)
        print("copied", f)
    else:
        print("missing", f)
</||DSML||tool_calls>