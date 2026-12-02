#!/usr/bin/env python3
from __future__ import annotations

import os

from aws_cdk import App
from bedrock_stack import BedrockLabellerStack

app = App(outdir="cdk.out")
model_arns = [arn.strip() for arn in os.environ["MODEL_ARNS"].split(",") if arn.strip()]
BedrockLabellerStack(app, "LabellingBedrockStack", model_arns=model_arns)
app.synth()
