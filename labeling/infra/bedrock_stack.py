from __future__ import annotations

from aws_cdk import CfnOutput, Duration, RemovalPolicy, Stack
from aws_cdk import aws_iam as iam
from aws_cdk import aws_s3 as s3
from constructs import Construct


class BedrockLabellerStack(Stack):
    def __init__(self, scope: Construct, construct_id: str, *, model_arns: list[str], **kwargs):
        super().__init__(scope, construct_id, **kwargs)

        bucket = s3.Bucket(
            self,
            "LabellingBatchBucket",
            encryption=s3.BucketEncryption.S3_MANAGED,
            block_public_access=s3.BlockPublicAccess.BLOCK_ALL,
            enforce_ssl=True,
            lifecycle_rules=[s3.LifecycleRule(expiration=Duration.days(30))],
            removal_policy=RemovalPolicy.RETAIN,
        )

        service_role = iam.Role(
            self,
            "LabellingBatchServiceRole",
            assumed_by=iam.ServicePrincipal(
                "bedrock.amazonaws.com",
                conditions={"StringEquals": {"aws:SourceAccount": self.account}},
            ),
            description="Assumed by Bedrock batch inference to read labelling inputs and write outputs.",
        )
        bucket.grant_read(service_role, "*/input/*")
        bucket.grant_put(service_role, "*/output/*")
        service_role.add_to_policy(
            iam.PolicyStatement(actions=["bedrock:InvokeModel"], resources=model_arns)
        )

        role = iam.Role(
            self,
            "LabellingBedrockRole",
            assumed_by=iam.AccountPrincipal(self.account),
            description="Assumed by the labeling package to call Bedrock and run batch labelling jobs.",
        )
        role.add_to_policy(
            iam.PolicyStatement(
                actions=["bedrock:InvokeModel", "bedrock:Converse"], resources=model_arns
            )
        )
        role.add_to_policy(
            iam.PolicyStatement(
                actions=[
                    "bedrock:CreateModelInvocationJob",
                    "bedrock:GetModelInvocationJob",
                    "bedrock:ListModelInvocationJobs",
                    "bedrock:StopModelInvocationJob",
                ],
                resources=[
                    *model_arns,
                    f"arn:aws:bedrock:{self.region}:{self.account}:model-invocation-job/*",
                ],
            )
        )
        role.add_to_policy(
            iam.PolicyStatement(actions=["iam:PassRole"], resources=[service_role.role_arn])
        )
        bucket.grant_read_write(role)

        CfnOutput(self, "LabellingBedrockRoleArn", value=role.role_arn)
        CfnOutput(self, "LabellingBatchServiceRoleArn", value=service_role.role_arn)
        CfnOutput(self, "LabellingBatchBucketName", value=bucket.bucket_name)
