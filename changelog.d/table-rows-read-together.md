- Faster: decode steps and prompts of a model whose n-gram tables stay in the computer's memory or on its disk (Qwen 4's). A step reads the table rows of all its users
  together and asks the system for every row before it reads the first, where it read one user's after another and waited for the disk once a row.
