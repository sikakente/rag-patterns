variable "region" {
  description = "AWS region for every resource. Bedrock model access must be enabled here."
  type        = string
  default     = "us-east-1"
}

variable "name" {
  description = "Prefix for resource names."
  type        = string
  default     = "rag-patterns"
}

variable "image_tag" {
  description = "Tag of the container image in ECR to run on Lambda (make deploy passes the git SHA)."
  type        = string
  default     = "latest"
}

variable "chat_model" {
  description = "Bedrock chat model id or inference profile id."
  type        = string
  default     = "anthropic.claude-3-5-haiku-20241022-v1:0"
}

variable "embed_model" {
  description = "Bedrock embedding model id."
  type        = string
  default     = "amazon.titan-embed-text-v2:0"
}

variable "bedrock_model_arns" {
  description = "Override the Bedrock ARNs the Lambda may invoke. Needed for cross-region inference profiles, which also require the underlying foundation-model ARNs in each region they route to."
  type        = list(string)
  default     = []
}

variable "artefact_prefix" {
  description = "S3 key prefix for the index artefacts."
  type        = string
  default     = "rag-patterns/index"
}

variable "lambda_memory_mb" {
  description = "Lambda memory. CPU scales with it; 2048 MB keeps FAISS and graph loading quick."
  type        = number
  default     = 2048
}

variable "lambda_timeout_s" {
  description = "Lambda timeout. API Gateway HTTP APIs cut requests at 30 seconds regardless."
  type        = number
  default     = 30
}

variable "throttle_rate" {
  description = "Steady-state requests per second allowed through API Gateway. Caps Bedrock spend on a public endpoint."
  type        = number
  default     = 2
}

variable "throttle_burst" {
  description = "Burst request allowance for API Gateway."
  type        = number
  default     = 5
}

variable "log_retention_days" {
  description = "CloudWatch log retention for the Lambda."
  type        = number
  default     = 14
}
