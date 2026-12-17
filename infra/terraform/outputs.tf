output "api_url" {
  description = "Base URL of the HTTP API."
  value       = aws_apigatewayv2_stage.default.invoke_url
}

output "artefact_bucket" {
  value = aws_s3_bucket.artefacts.id
}

output "ecr_repository_url" {
  value = aws_ecr_repository.api.repository_url
}

output "account_id" {
  value = data.aws_caller_identity.current.account_id
}
