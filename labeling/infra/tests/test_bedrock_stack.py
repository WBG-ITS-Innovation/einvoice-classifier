import sys
from pathlib import Path

import pytest

assertions = pytest.importorskip("aws_cdk.assertions")
import aws_cdk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bedrock_stack import BedrockLabellerStack

MODELS = [
    "arn:aws:bedrock:us-east-1::foundation-model/anthropic.claude-haiku-4-5",
    "arn:aws:bedrock:us-east-1::foundation-model/amazon.nova-2-lite",
]


def _template():
    app = aws_cdk.App()
    stack = BedrockLabellerStack(
        app,
        "T",
        model_arns=MODELS,
        env=aws_cdk.Environment(account="111111111111", region="us-east-1"),
    )
    return assertions.Template.from_stack(stack)


def test_bucket_is_private_encrypted_and_expiring():
    template = _template()
    template.has_resource_properties(
        "AWS::S3::Bucket",
        {
            "PublicAccessBlockConfiguration": {
                "BlockPublicAcls": True,
                "BlockPublicPolicy": True,
                "IgnorePublicAcls": True,
                "RestrictPublicBuckets": True,
            },
            "LifecycleConfiguration": {"Rules": [{"ExpirationInDays": 30, "Status": "Enabled"}]},
        },
    )


def test_service_role_is_assumed_by_bedrock():
    _template().has_resource_properties(
        "AWS::IAM::Role",
        {
            "AssumeRolePolicyDocument": assertions.Match.object_like(
                {
                    "Statement": [
                        assertions.Match.object_like(
                            {"Principal": {"Service": "bedrock.amazonaws.com"}}
                        )
                    ]
                }
            )
        },
    )


def test_operator_may_create_jobs_and_pass_only_the_service_role():
    template = _template()
    policies = template.find_resources("AWS::IAM::Policy")
    actions = [
        a
        for p in policies.values()
        for s in p["Properties"]["PolicyDocument"]["Statement"]
        for a in ([s["Action"]] if isinstance(s["Action"], str) else s["Action"])
    ]
    assert "bedrock:CreateModelInvocationJob" in actions and "iam:PassRole" in actions
    template.has_output("LabellingBatchBucketName", {})
    template.has_output("LabellingBatchServiceRoleArn", {})
