"""Reproduce every initialization-dependent PINN experiment, 2026-11-21.

LLM-assisted level 4, ChatGPT GPT-6, 2026-11-21.
Run each phase through --phase b/scan/optscan/lambda/long/activation/architecture
or --phase all. Prior caches are deliberately not copied into this folder.
Revised by Claude (Anthropic), 2026-11-22: added phase 'b' (part b, Forward Euler) so that
--phase all regenerates every figure and result used in the report.
Revised by Claude (Anthropic), 2026-11-26: added phase 'verify' (verify_pinn.py).
"""
# Explanatory comments for beginners added by Claude (Anthropic), 2026-12-13.
# The code itself is unchanged.
#
# argparse reads options from the command line, here --phase.
import argparse
from nn_week42 import INIT_ID

def main():
    # Define the option --phase: allowed values in choices, 'all' if not given.
    parser=argparse.ArgumentParser()
    parser.add_argument('--phase',choices=('all','verify','b','scan','optscan','lambda','long','activation','architecture'),default='all')
    # a.phase is the value given on the command line.
    a=parser.parse_args()
    print('Initialization:',INIT_ID,flush=True)
    # Each block imports the main function of one study under the name run and
    # calls it. Importing inside the if means that only the studies asked for are
    # loaded.
    if a.phase in ('all','verify'):
        from verify_pinn import main as run
        run()
    if a.phase in ('all','b'):
        from part_b import main as run
        run()
    if a.phase in ('all','scan'):
        from scan_adam import main as run
        run()
    if a.phase in ('all','optscan'):
        from optimizer_scan import main as run
        run()
    if a.phase in ('all','lambda'):
        from lambda_scan import main as run
        run()
    if a.phase in ('all','long'):
        from long_runs import main as run
        run()
        from part_c import compare
        compare()
    if a.phase in ('all','activation'):
        from part_c import activation_study, relu_profiles, activation_max_error_over_time
        activation_study()
        relu_profiles()
        activation_max_error_over_time()
    if a.phase in ('all','architecture'):
        from architecture_study import main as run
        run()

# Runs main() only when the file is started directly, not when imported.
if __name__=='__main__':main()
