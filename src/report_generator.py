import os
import argparse
import pandas as pd

from .config import settings
from .utils import load_json

CARTPOLE_DOC_URL = "https://gymnasium.farama.org/environments/classic_control/cart_pole/"
CARTPOLE_CODE_URL = "https://github.com/Farama-Foundation/Gymnasium/blob/main/gymnasium/envs/classic_control/cartpole.py"


def artifacts_exist(run_dir: str) -> bool:
    return (
        os.path.exists(os.path.join(run_dir, "run_config.json")) and
        os.path.exists(os.path.join(run_dir, "train_metrics.csv")) and
        os.path.exists(os.path.join(run_dir, "eval_metrics.json")) and
        os.path.exists(os.path.join(run_dir, "plots", "training_return.png")) and
        os.path.exists(os.path.join(run_dir, "plots", "epsilon.png")) and
        os.path.exists(os.path.join(run_dir, "plots", "loss.png")) and
        os.path.exists(os.path.join(run_dir, "media", "eval_frames_montage.png"))
    )


def _missing_artifacts(run_dir: str) -> list[str]:
    rels = [
        "run_config.json",
        "train_metrics.csv",
        "eval_metrics.json",
        os.path.join("plots", "training_return.png"),
        os.path.join("plots", "epsilon.png"),
        os.path.join("plots", "loss.png"),
        os.path.join("media", "eval_frames_montage.png"),
    ]
    return [rel for rel in rels if not os.path.exists(os.path.join(run_dir, rel))]


def generate_report_md(run_dir: str, out_path: str) -> None:
    if not artifacts_exist(run_dir):
        raise FileNotFoundError(f"Run dir is missing required artifacts: {_missing_artifacts(run_dir)}")

    cfg = load_json(os.path.join(run_dir, "run_config.json"))
    evalm = load_json(os.path.join(run_dir, "eval_metrics.json"))
    _ = pd.read_csv(os.path.join(run_dir, "train_metrics.csv"))

    n_transitions = int(cfg["total_env_steps"])

    obs_features = [
        ("cart_position", "Horizontal position of the cart on the track", "float"),
        ("cart_velocity", "Cart velocity", "float"),
        ("pole_angle", "Angle of the pole from upright", "float"),
        ("pole_angular_velocity", "Angular velocity of the pole", "float"),
    ]

    report: list[str] = []

    report.append("# Developing a Reinforcement Learning Agent (APA Style Report)\n")
    report.append("## Title Page\n")
    report.append(f"**Title:** Developing a DQN Reinforcement Learning Agent for {settings.environment_id}\n")
    report.append("**Author:** Jeff Pursley\n")
    report.append("**Course:** Reinforcement Learning Applications\n")
    report.append("**Date:** 2026-02-12\n")

    report.append("## 1. Name and Purpose of the Agent\n")
    report.append(
        f"**{settings.app_name}** is a reinforcement learning agent designed to solve the **{settings.environment_id}** control task in the Gymnasium "
        "simulation environment. The agent learns through trial and error to choose discrete left or right actions that keep a pole balanced upright on "
        "a moving cart for as long as possible. The environment provides a reward of 1 for every time step the pole remains balanced, and an episode ends "
        "when the cart position or pole angle exceeds the allowed thresholds (Farama Foundation, 2023).\n"
    )

    report.append("## 2. Algorithms Used\n")
    report.append(
        "This project uses a **Deep Q Network (DQN)** algorithm. DQN approximates the action value function Q(s, a) with a neural network and learns from "
        "temporal difference targets. The state is the 4 feature observation vector, actions are discrete left or right pushes, and the reward is the per step "
        "survival reward. Actions are selected with an epsilon greedy policy that decays from exploration to exploitation. Experience replay breaks correlation "
        "between consecutive samples, and a separate target network stabilizes bootstrapped targets (Mnih et al., 2015).\n"
    )

    report.append("## 3. Dataset Information\n")
    report.append("### 3.1 Dataset source/link\n")
    report.append(
        f"The primary data source is the Gymnasium CartPole-v1 environment (documentation: {CARTPOLE_DOC_URL}; reference implementation: {CARTPOLE_CODE_URL}). "
        "Training data are generated online as the agent interacts with the environment.\n"
    )
    report.append("### 3.2 Number of records\n")
    report.append(f"The agent collected {n_transitions} transitions (one per environment step).\n")
    report.append("### 3.3 Number of features\n")
    report.append("The observation vector has 4 features, and the action space has 2 discrete actions.\n")

    report.append("### 3.4 Description of features\n")
    for name, desc, dtype in obs_features:
        report.append(f"- {name}: {desc} ({dtype})\n")

    report.append("### 3.5 Preprocessing steps\n")
    report.append(
        "Observations are used as continuous floats. Transitions are stored in a replay buffer and sampled as mini batches after a warm up period. Terminal "
        "transitions use a done mask so the bootstrap term is removed (Sutton & Barto, 2018).\n"
    )

    report.append("## 4. Libraries, Toolkits, and Frameworks\n")
    report.append(
        "- Gymnasium: environment API and CartPole-v1 task\n"
        "- PyTorch: neural network and optimization\n"
        "- NumPy and Pandas: metrics logging\n"
        "- Matplotlib: plots and montage\n"
        "- pygame: rendering support\n"
    )

    report.append("## 5. Application Design and Implementation\n")
    report.append(
        "Training collects transitions (s, a, r, s', done) from environment interaction and stores them in a replay buffer. After warm up, mini batches are "
        "sampled to update the Q network by minimizing temporal difference error. A target network is synced periodically. Evaluation uses epsilon = 0.\n"
    )

    report.append("## 6. Instructions for Running the Agent\n")
    report.append(
        "1. pip install -r requirements.txt\n"
        "2. python -m src.train\n"
        "3. python -m src.report_generator --run_dir runs/run_YYYYMMDD_HHMMSS --out report/report_apa.md --format md\n"
        "4. python -m src.report_generator --run_dir runs/run_YYYYMMDD_HHMMSS --out report/PoleMaster_APA_Report.docx --format docx\n"
    )

    report.append("## 7. Results\n")
    report.append(f"Run directory: {run_dir}\n")
    report.append(
        f"Mean return: {evalm['return_mean']:.2f}, std: {evalm['return_std']:.2f}, min: {evalm['return_min']:.2f}, max: {evalm['return_max']:.2f}\n"
    )
    report.append(f"![Training Episode Return]({os.path.join(run_dir, 'plots', 'training_return.png')})\n")
    report.append(f"![Epsilon]({os.path.join(run_dir, 'plots', 'epsilon.png')})\n")
    report.append(f"![Loss]({os.path.join(run_dir, 'plots', 'loss.png')})\n")
    report.append(f"![Evaluation Frames Montage]({os.path.join(run_dir, 'media', 'eval_frames_montage.png')})\n")

    report.append("## 8. Discussion and Insights\n")
    report.append(
        "The agent improves as returns increase. DQN performance depends on hyperparameters. CartPole is a small benchmark; stronger evidence includes multiple "
        "seeds and confidence intervals. Potential improvements include Double DQN and prioritized replay (Sutton & Barto, 2018).\n"
    )

    report.append("## 9. References\n")
    report.append(
        "Farama Foundation. (2023). Gymnasium: A standard interface for reinforcement learning environments (Software documentation). https://gymnasium.farama.org/\n\n"
        "Mnih, V., et al. (2015). Human level control through deep reinforcement learning. Nature, 518(7540), 529-533.\n\n"
        "Paszke, A., et al. (2019). PyTorch: An imperative style, high performance deep learning library. Advances in Neural Information Processing Systems, 32.\n\n"
        "Sutton, R. S., & Barto, A. G. (2018). Reinforcement learning: An introduction (2nd ed.). MIT Press.\n"
    )

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("".join(report))


def generate_report_docx(run_dir: str, out_path: str) -> None:
    from docx import Document
    from docx.shared import Inches, Pt
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml.ns import qn

    if not artifacts_exist(run_dir):
        raise FileNotFoundError(f"Run dir is missing required artifacts: {_missing_artifacts(run_dir)}")

    cfg = load_json(os.path.join(run_dir, "run_config.json"))
    evalm = load_json(os.path.join(run_dir, "eval_metrics.json"))
    n_transitions = int(cfg["total_env_steps"])

    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"
    style._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    style.font.size = Pt(12)
    style.paragraph_format.line_spacing = 2.0

    p = doc.add_paragraph("Developing a Reinforcement Learning Agent")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.runs[0].bold = True
    doc.add_paragraph("Jeff Pursley").alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_paragraph("Reinforcement Learning Applications").alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_paragraph("Date: 2026-02-12").alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_page_break()

    def heading(text: str):
        r = doc.add_paragraph().add_run(text)
        r.bold = True

    heading("Name and Purpose of the Agent")
    doc.add_paragraph(
        f"{settings.app_name} is a reinforcement learning agent designed to solve the {settings.environment_id} control task in the Gymnasium simulation "
        "environment. The agent learns through trial and error to choose discrete left or right actions that keep a pole balanced upright on a moving cart for "
        "as long as possible. The environment provides a reward of 1 for every time step the pole remains balanced, and an episode ends when the cart position "
        "or pole angle exceeds allowed thresholds (Farama Foundation, 2023)."
    )

    heading("Algorithms Used")
    doc.add_paragraph(
        "This project uses Deep Q Network (DQN). DQN approximates Q(s, a) with a neural network and learns from temporal difference targets. The state is the "
        "4 feature observation vector, actions are left or right pushes, and reward is per step survival. Experience replay and a target network improve training "
        "stability (Mnih et al., 2015)."
    )

    heading("Dataset Information")
    doc.add_paragraph(f"Dataset source/link: {CARTPOLE_DOC_URL} and {CARTPOLE_CODE_URL}")
    doc.add_paragraph(f"Number of records: {n_transitions} transitions.")
    doc.add_paragraph("Number of features: 4 observation features; 2 discrete actions.")
    doc.add_paragraph("Preprocessing: replay sampling, done masking, float32 tensors, Huber loss.")

    heading("Libraries, Toolkits, and Frameworks")
    doc.add_paragraph("Gymnasium, PyTorch, NumPy, Pandas, Matplotlib, pygame.")

    heading("Application Design and Implementation")
    doc.add_paragraph(
        "Training collects transitions (s, a, r, s', done) and stores them in a replay buffer. After warm up, mini batches update the Q network by minimizing "
        "temporal difference error. A target network is synced periodically. Evaluation uses epsilon = 0."
    )

    heading("Instructions for Running the Agent")
    doc.add_paragraph("1. pip install -r requirements.txt")
    doc.add_paragraph("2. python -m src.train")
    doc.add_paragraph("3. python -m src.report_generator --run_dir runs/run_YYYYMMDD_HHMMSS --out report/PoleMaster_APA_Report.docx --format docx")

    heading("Results")
    doc.add_paragraph(f"Run directory: {run_dir}")
    doc.add_paragraph(
        f"Evaluation at global step {evalm['global_step']} over {evalm['eval_episodes']} episodes: mean return {evalm['return_mean']:.2f}, std {evalm['return_std']:.2f}, "
        f"min {evalm['return_min']:.2f}, max {evalm['return_max']:.2f}, mean episode length {evalm['episode_len_mean']:.2f}."
    )

    for title, rel in [
        ("Training Episode Returns", os.path.join("plots", "training_return.png")),
        ("Epsilon Schedule", os.path.join("plots", "epsilon.png")),
        ("Training Loss", os.path.join("plots", "loss.png")),
        ("Evaluation Frames Montage", os.path.join("media", "eval_frames_montage.png")),
    ]:
        path = os.path.join(run_dir, rel)
        if os.path.exists(path):
            doc.add_paragraph(title)
            doc.add_picture(path, width=Inches(6.0))

    heading("Discussion and Insights")
    doc.add_paragraph(
        "The agent improves as episode returns increase. DQN performance depends on hyperparameters. CartPole is a small benchmark; stronger evidence includes "
        "multiple seeds and confidence intervals. Potential improvements include Double DQN and prioritized replay (Sutton & Barto, 2018)."
    )

    heading("References")
    doc.add_paragraph("Farama Foundation. (2023). Gymnasium (Software documentation). https://gymnasium.farama.org/")
    doc.add_paragraph("Mnih, V., et al. (2015). Human level control through deep reinforcement learning. Nature, 518(7540), 529-533.")
    doc.add_paragraph("Paszke, A., et al. (2019). PyTorch. Advances in Neural Information Processing Systems, 32.")
    doc.add_paragraph("Sutton, R. S., & Barto, A. G. (2018). Reinforcement learning: An introduction (2nd ed.). MIT Press.")

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    doc.save(out_path)


def main():
    parser = argparse.ArgumentParser(description="Generate APA report from an existing run directory.")
    parser.add_argument("--run_dir", type=str, required=True, help="Path to a run directory under runs/")
    parser.add_argument("--out", type=str, default="report/report_apa.md", help="Output report path")
    parser.add_argument("--format", type=str, choices=["md", "docx"], default="md", help="Report format")
    args = parser.parse_args()

    if args.format == "md":
        generate_report_md(run_dir=args.run_dir, out_path=args.out)
    else:
        generate_report_docx(run_dir=args.run_dir, out_path=args.out)

    print(f"Generated report: {args.out}")


if __name__ == "__main__":
    main()
