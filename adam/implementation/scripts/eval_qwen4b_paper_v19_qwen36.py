"""Cross-backbone runner for v19 budget-safe rival-audit Qwen4B controller on qwen3.6-35b-a3b."""
from scripts import eval_qwen4b_paper_v19, run_paper_adma as paper
from scripts.eval_qwen4b_paper_qwen36 import dispatch_create_counter


def main():
    paper.create_counter = dispatch_create_counter
    eval_qwen4b_paper_v19.main()


if __name__ == "__main__":
    main()
