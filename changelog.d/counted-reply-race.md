- Platform routes (`--platform-answer-bytes`): on a busy machine a request could stop the engine's scheduler, after which every request waited
  for ever; the scheduler now reads a counted reply's count once a step. A counted reply whose count stops coming (its request's thread gone) is
  ended with an error after 30 seconds instead of holding its place.
