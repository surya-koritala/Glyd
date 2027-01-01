- Glyd Code sends what you write to another provider only when you chose it: in `/models`, or for an agent in your own settings. The agents and commands that a project brings work on the
  chat's model, and a line in the chat says where the project names another provider's model for one. With a project whose settings turn Glyd off, or change the way to its model, nothing is
  sent, and Glyd Code says why. A provider that a project brings has "(this project's)" after its name in the list of models. It works
  with the packages `openai-compatible` and `anthropic-compatible`. One that needs a key of yours, or works with another package, stands in your own settings,
  `~/.config/glyd/code/opencode.json`; where only the project names it, Glyd Code says which address the key goes to and shows the lines to put there.
