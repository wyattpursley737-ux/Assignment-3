import os
import glob

from .train import train
from .report_generator import generate_report_docx, generate_report_md

def latest_run_dir() -> str | None:
    runs = sorted(glob.glob(os.path.join("runs", "run_*")))
    return runs[-1] if runs else None

def main():
    print("PoleMaster RL Agent (CartPole-v1, DQN)")
    while True:
        print()
        print("Menu:")
        print("1) Train new run")
        print("2) Generate DOCX report for latest run")
        print("3) Generate MD report for latest run")
        print("4) Exit")
        choice = input("Select (1-4): ").strip()

        if choice == "1":
            run_dir = train()
            print(f"Finished run: {run_dir}")

        elif choice == "2":
            run_dir = latest_run_dir()
            if run_dir is None:
                print("No runs found. Train first.")
                continue
            out_path = os.path.join("report", "PoleMaster_APA_Report.docx")
            generate_report_docx(run_dir=run_dir, out_path=out_path)
            print(f"Generated: {out_path}")

        elif choice == "3":
            run_dir = latest_run_dir()
            if run_dir is None:
                print("No runs found. Train first.")
                continue
            out_path = os.path.join("report", "report_apa.md")
            generate_report_md(run_dir=run_dir, out_path=out_path)
            print(f"Generated: {out_path}")

        elif choice == "4":
            break
        else:
            print("Invalid choice.")

if __name__ == "__main__":
    main()
