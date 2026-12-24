"""Train/evaluate the packaged model; optionally classify a redacted email from a local file."""
import argparse
import json
from pathlib import Path
from phishing.model import train_and_evaluate, classify
from phishing.data import DATASET_PATH

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset",type=Path,default=DATASET_PATH)
    parser.add_argument("--email-file",type=Path,help="UTF-8 fictional/redacted text file (processed locally)")
    parser.add_argument("--output",type=Path,help="Optional new JSON output file")
    args=parser.parse_args()
    try:
        model,evaluation=train_and_evaluate(args.dataset)
        if args.email_file and args.email_file.stat().st_size > 100_000:
            raise ValueError("Email file too large.")
        response={"evaluation":evaluation.as_dict()}
        if args.email_file:
            response["analysis"]=classify(model,args.email_file.read_text(encoding="utf-8"))
        if args.output:
            with args.output.open("x",encoding="utf-8") as f:
                json.dump(response,f,indent=2)
        # Console compact: per-row predictions remain available in the optional report.
        compact={**response,"evaluation":{k:v for k,v in response["evaluation"].items() if k!="test_predictions"}}
        print(json.dumps(compact,indent=2))
    except (OSError,ValueError) as exc:
        parser.exit(2,f"Error: {exc}\n")

if __name__ == "__main__":
    main()
