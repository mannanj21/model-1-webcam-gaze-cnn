from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import load_training_config
from .data import audit, read_recordings


def main() -> None:
    parser = argparse.ArgumentParser(prog="gaze-heatmap")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("audit", "train-baseline"):
        item = commands.add_parser(name)
        item.add_argument("--input", required=True)
        item.add_argument("--output", required=True)
        if name == "train-baseline":
            item.add_argument("--config", help="YAML configuration path")
    cnn = commands.add_parser("train-cnn")
    cnn.add_argument("--input", required=True)
    cnn.add_argument("--output", required=True)
    cnn.add_argument("--config", help="YAML configuration path")
    cnn.add_argument("--device", default="cpu")
    provenance = commands.add_parser("record-provenance")
    provenance.add_argument("--asset", required=True, help="local raw archive/checkpoint; it is not copied")
    provenance.add_argument("--output", required=True)
    provenance.add_argument("--source-url", required=True)
    provenance.add_argument("--version", required=True)
    provenance.add_argument("--terms", required=True)
    provenance.add_argument("--exclude", action="append", default=[], help="documented exclusion (may be repeated)")
    demo = commands.add_parser("serve-demo")
    demo.add_argument("--model", required=True)
    demo.add_argument("--model-type", choices=("baseline", "cnn"), default="baseline")
    demo.add_argument("--host", default="127.0.0.1")
    demo.add_argument("--port", type=int, default=8000)
    webcam = commands.add_parser("serve-webcam")
    webcam.add_argument("--checkpoint", required=True, help="all-data CNN checkpoint for experimental webcam inference")
    webcam.add_argument("--output", default="runs/webcam", help="new local webcam-session outputs")
    webcam.add_argument("--host", default="127.0.0.1")
    webcam.add_argument("--port", type=int, default=8001)
    cilia = commands.add_parser("prepare-cilia")
    cilia.add_argument("--source", required=True, help="folder containing Metadata_Participants.csv and Eye-tracking Output/")
    cilia.add_argument("--output", required=True, help="new canonical CSV output path")
    cilia.add_argument("--screen-width", type=int, default=1280)
    cilia.add_argument("--screen-height", type=int, default=1024)
    select = commands.add_parser("select-recordings")
    select.add_argument("--input", required=True)
    select.add_argument("--output", required=True)
    select.add_argument("--prefix", required=True, help="recording_id prefix, e.g. 6:")
    select_many = commands.add_parser("select-recording-prefixes")
    select_many.add_argument("--input", required=True); select_many.add_argument("--output", required=True)
    select_many.add_argument("--prefix", action="append", required=True, help="recording_id prefix; repeat for each protocol session")
    predict = commands.add_parser("predict")
    predict.add_argument("--input", required=True)
    predict.add_argument("--model", required=True)
    cnn_predict = commands.add_parser("predict-cnn")
    cnn_predict.add_argument("--input", required=True)
    cnn_predict.add_argument("--checkpoint", required=True)
    cnn_predict.add_argument("--device", default="cpu")
    baseline_cv = commands.add_parser("evaluate-baseline-cv")
    baseline_cv.add_argument("--input", required=True); baseline_cv.add_argument("--output", required=True); baseline_cv.add_argument("--config", help="YAML configuration path"); baseline_cv.add_argument("--folds", type=int, default=4)
    cnn_cv = commands.add_parser("evaluate-cnn-cv")
    cnn_cv.add_argument("--input", required=True); cnn_cv.add_argument("--output", required=True); cnn_cv.add_argument("--config", help="YAML configuration path"); cnn_cv.add_argument("--folds", type=int, default=4); cnn_cv.add_argument("--device", default="cpu")
    cnn_select = commands.add_parser("select-cnn-architecture")
    cnn_select.add_argument("--input", required=True); cnn_select.add_argument("--output", required=True); cnn_select.add_argument("--config", help="YAML configuration path"); cnn_select.add_argument("--folds", type=int, default=4); cnn_select.add_argument("--device", default="cpu")
    cnn_all = commands.add_parser("train-cnn-all")
    cnn_all.add_argument("--input", required=True); cnn_all.add_argument("--output", required=True); cnn_all.add_argument("--config", help="YAML configuration path"); cnn_all.add_argument("--device", default="cpu")
    frontiers_cv = commands.add_parser("evaluate-frontiers-cnn-lstm-cv")
    frontiers_cv.add_argument("--input", required=True); frontiers_cv.add_argument("--output", required=True); frontiers_cv.add_argument("--config", help="YAML configuration path"); frontiers_cv.add_argument("--folds", type=int, default=4); frontiers_cv.add_argument("--device", default="cpu")
    frontiers_all = commands.add_parser("train-frontiers-cnn-lstm-all")
    frontiers_all.add_argument("--input", required=True); frontiers_all.add_argument("--output", required=True); frontiers_all.add_argument("--config", help="YAML configuration path"); frontiers_all.add_argument("--device", default="cpu")
    frontiers_predict = commands.add_parser("predict-frontiers-cnn-lstm")
    frontiers_predict.add_argument("--input", required=True); frontiers_predict.add_argument("--checkpoint", required=True); frontiers_predict.add_argument("--device", default="cpu")
    jmir_cv = commands.add_parser("evaluate-jmir-scanpath-cv")
    jmir_cv.add_argument("--input", required=True); jmir_cv.add_argument("--output", required=True); jmir_cv.add_argument("--config", help="YAML configuration path"); jmir_cv.add_argument("--folds", type=int, default=4); jmir_cv.add_argument("--device", default="cpu")
    jmir_all = commands.add_parser("train-jmir-scanpath-all")
    jmir_all.add_argument("--input", required=True); jmir_all.add_argument("--output", required=True); jmir_all.add_argument("--config", help="YAML configuration path"); jmir_all.add_argument("--device", default="cpu")
    jmir_predict = commands.add_parser("predict-jmir-scanpath")
    jmir_predict.add_argument("--input", required=True); jmir_predict.add_argument("--checkpoint", required=True); jmir_predict.add_argument("--device", default="cpu")
    export = commands.add_parser("export-participant")
    export.add_argument("--input", required=True, help="canonical CSV or Parquet")
    export.add_argument("--participant-id", required=True)
    export.add_argument("--output", required=True, help="new JSON payload path")
    uncertainty = commands.add_parser("report-oof-uncertainty")
    uncertainty.add_argument("--scores", required=True, help="outer_fold_child_scores.csv")
    uncertainty.add_argument("--output", required=True)
    uncertainty.add_argument("--replicates", type=int, default=2000)
    args = parser.parse_args()
    if args.command == "audit":
        frame = read_recordings(args.input, require_labels=False)
        result = audit(frame)
        Path(args.output).mkdir(parents=True, exist_ok=True)
        (Path(args.output) / "audit.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(result, indent=2))
    elif args.command == "train-baseline":
        from .classifier import train_baseline
        metrics = train_baseline(read_recordings(args.input, require_labels=True), load_training_config(args.config), args.output)
        print(json.dumps(metrics, indent=2))
    elif args.command == "train-cnn":
        from .cnn import train_cnn_baseline
        metrics = train_cnn_baseline(read_recordings(args.input, require_labels=True), load_training_config(args.config), args.output, args.device)
        print(json.dumps(metrics, indent=2))
    elif args.command == "record-provenance":
        from .provenance import write_provenance
        record = write_provenance(args.asset, args.output, args.source_url, args.version, args.terms, args.exclude)
        print(json.dumps(record, indent=2))
    elif args.command == "serve-demo":
        from .demo import create_demo_app
        try:
            import uvicorn
        except ImportError as exc:
            raise RuntimeError("demo support requires: pip install -e '.[api]'") from exc
        uvicorn.run(create_demo_app(args.model, args.model_type), host=args.host, port=args.port)
    elif args.command == "serve-webcam":
        from .webcam_demo import create_webcam_app
        try:
            import uvicorn
        except ImportError as exc:
            raise RuntimeError("webcam app requires: pip install -e '.[api,cnn]'") from exc
        uvicorn.run(create_webcam_app(args.checkpoint, args.output), host=args.host, port=args.port)
    elif args.command == "prepare-cilia":
        from .cilia import prepare_cilia
        result = prepare_cilia(args.source, args.output, args.screen_width, args.screen_height)
        print(json.dumps(result, indent=2))
    elif args.command == "select-recordings":
        from .selection import select_recording_prefix
        result = select_recording_prefix(args.input, args.output, args.prefix)
        print(json.dumps(result, indent=2))
    elif args.command == "select-recording-prefixes":
        from .selection import select_recording_prefixes
        result = select_recording_prefixes(args.input, args.output, args.prefix)
        print(json.dumps(result, indent=2))
    elif args.command == "predict-cnn":
        from .cnn import predict_cnn_recordings
        result = predict_cnn_recordings(read_recordings(args.input), args.checkpoint, args.device)
        print(json.dumps(result.__dict__, indent=2))
    elif args.command == "evaluate-baseline-cv":
        from .classifier import evaluate_baseline_cv
        result = evaluate_baseline_cv(read_recordings(args.input, require_labels=True), load_training_config(args.config), args.output, args.folds)
        print(json.dumps(result, indent=2))
    elif args.command == "evaluate-cnn-cv":
        from .cnn import evaluate_cnn_cv
        result = evaluate_cnn_cv(read_recordings(args.input, require_labels=True), load_training_config(args.config), args.output, args.folds, args.device)
        print(json.dumps(result, indent=2))
    elif args.command == "select-cnn-architecture":
        from .cnn import select_cnn_architecture_nested_cv
        result = select_cnn_architecture_nested_cv(read_recordings(args.input, require_labels=True), load_training_config(args.config), args.output, args.folds, args.device)
        print(json.dumps(result, indent=2))
    elif args.command == "train-cnn-all":
        from .cnn import train_cnn_all_data
        result = train_cnn_all_data(read_recordings(args.input, require_labels=True), load_training_config(args.config), args.output, args.device)
        print(json.dumps(result, indent=2))
    elif args.command == "evaluate-frontiers-cnn-lstm-cv":
        from .frontiers import evaluate_frontiers_cnn_lstm_cv
        result = evaluate_frontiers_cnn_lstm_cv(read_recordings(args.input, require_labels=True), load_training_config(args.config), args.output, args.folds, args.device)
        print(json.dumps(result, indent=2))
    elif args.command == "train-frontiers-cnn-lstm-all":
        from .frontiers import train_frontiers_cnn_lstm_all
        result = train_frontiers_cnn_lstm_all(read_recordings(args.input, require_labels=True), load_training_config(args.config), args.output, args.device)
        print(json.dumps(result, indent=2))
    elif args.command == "predict-frontiers-cnn-lstm":
        from .frontiers import predict_frontiers_cnn_lstm
        result = predict_frontiers_cnn_lstm(read_recordings(args.input), args.checkpoint, args.device)
        print(json.dumps(result.__dict__, indent=2))
    elif args.command == "evaluate-jmir-scanpath-cv":
        from .jmir import evaluate_jmir_scanpath_cv
        result = evaluate_jmir_scanpath_cv(read_recordings(args.input, require_labels=True), load_training_config(args.config), args.output, args.folds, args.device)
        print(json.dumps(result, indent=2))
    elif args.command == "train-jmir-scanpath-all":
        from .jmir import train_jmir_scanpath_all
        result = train_jmir_scanpath_all(read_recordings(args.input, require_labels=True), load_training_config(args.config), args.output, args.device)
        print(json.dumps(result, indent=2))
    elif args.command == "predict-jmir-scanpath":
        from .jmir import predict_jmir_scanpath
        result = predict_jmir_scanpath(read_recordings(args.input), args.checkpoint, args.device)
        print(json.dumps(result.__dict__, indent=2))
    elif args.command == "export-participant":
        source = read_recordings(args.input)
        selected = source[source.participant_id == str(args.participant_id)].drop(columns=["label"], errors="ignore")
        if selected.empty:
            raise ValueError(f"participant {args.participant_id!r} was not found")
        destination = Path(args.output)
        if destination.exists():
            raise FileExistsError(f"refusing to overwrite existing export: {destination}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps({"records": selected.to_dict(orient="records")}, indent=2), encoding="utf-8")
        print(json.dumps({"output": str(destination), "records": len(selected), "label_removed": "label" in source.columns}, indent=2))
    elif args.command == "report-oof-uncertainty":
        import pandas as pd
        from .uncertainty import stratified_bootstrap_intervals
        result = stratified_bootstrap_intervals(pd.read_csv(args.scores), replicates=args.replicates)
        destination = Path(args.output)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result, indent=2))
    else:
        from .classifier import predict_recordings
        result = predict_recordings(read_recordings(args.input), args.model)
        print(json.dumps(result.__dict__, indent=2))


if __name__ == "__main__":
    main()
