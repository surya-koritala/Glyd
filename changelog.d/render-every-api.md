### Added
- **A server renders requests of every API for a router**: `/v1/messages/render` and `/v1/responses/render` beside the chat's and the completion's, with tools, as llm-d's router asks for them. A form of the reply goes along as `structured_outputs`, which `/inference/v1/generate` now takes; what token ids cannot say is named in `not_carried`, and refused there.
