# Changelog

All notable user-facing changes. Measurement history, floors and refuted
ideas live in [research/codec/CHANGELOG-BENCH.md](research/codec/CHANGELOG-BENCH.md).
Versioning follows [SemVer](https://semver.org); the on-disk format has its
own version in every block header (v6, v7) and every release decodes
every earlier format.

## v0.50.0 — 2027-01-01

- A chat that has become too long goes on also when the model writes no summary of it: the last summary, your messages and the latest part are kept, and a line in the chat says
  so. Glyd's own models are asked for a summary in a way that small ones answer too.
- `glyd`, `glyd code` and Glyd Code's list of models ask the Hugging Face Hub for much less when they look at what runs on your computer, and for nothing at the next start: what it said of a model is kept for a day in your own state folder, for these looks alone, and the catalog says which ready-made downloads there are. A download, a load and a check ask the Hub as it is now.
- Glyd Code opens with whatever stands in your settings: one that the model can't run with, such as a chat template whose file is gone, is left out, and `glyd code` says which one and why. On the settings screen it stands as you saved it, with the reason. Before, Glyd Code didn't start any more.
- *Resume* goes on at once with the stopped download of a model that you had found by its name. Pressed right after *Stop* it said that the model isn't one of those offered.
- While a model downloads, the look for other models is not begun anew every second where one of them gave no answer.
- `glyd tune NAME --undo` knows a model by any of its names, and `glyd fit NAME` what was measured with a ready-made download of it.
- When a model's download ends on Glyd Code's page, you're always asked whether to use the model, even where the last part took less than a second.
- Glyd Code is told how much of a chat was found in the cache, and shows it with the tokens of each step.
- `glyd connect TOOL --check` and the *Test* button ask a model again where its first reply is not the tool call it was asked for, three times at most, and say which try it was.
- `glyd connect` lists the tools it knows: which are on this computer, which are connected to a Glyd server that runs, and which need an update because the server's port, model or context is another now. `glyd connect TOOL` prints the lines for one, as before, and `--json` gives the list, a tool or its `--check` to a program.
- `glyd connect TOOL --write` takes the model that the background service has loaded, or its default, and writes the context that this model has there. In a shell of Glyd Code's agent it is refused: the files of your tools are yours to change.
- `glyd connect TOOL --disconnect` takes Glyd out of the tool's settings file again. A file that is as Glyd left it is given back as it was, byte for byte; in one that you have changed since, only Glyd's lines go, and a copy is kept.
- Glyd Code's settings connect your other apps: which of the tools that Glyd knows are on this computer, which use your models already, and a button that connects one. You see the lines that go into its file before you say yes, and *Disconnect* gives the file back as it was. Where Glyd does not run in the background yet, it turns that on first, once you say yes.
- Glyd Code's settings add tool servers (MCP) by their command or address, turn them on and off, and remove them. The whole command and what it can do is shown before anything starts.
- Glyd Code looks for an Ollama or LM Studio on this computer only where your own settings name it. Beside Glyd's background service it had that load each of your models, one after the other.
- Where Glyd Code shows the command that starts a connected app, or the lines for one that you set up yourself, a button copies it.
- A download that was cut off is counted by what has come of it: in `glyd ls`, in the list of your models in Glyd Code, and where Glyd says how much there is to download. It is no longer refused for want of room on the disk that its own part already has.
- `glyd doctor` says three things more: whether the background service runs and starts at login, which downloads of models were cut off and what they take, and whether a newer Glyd waits to be put in place. The service's own port is no longer noted as taken by another program. With `--json` each check also has a name in plain words, what is wrong in a sentence, and what Glyd can do about it.
- `glyd update --check --json` says what is installed, what is newest and how large its download is, for a program to read.
- In a shell of Glyd Code's agent, `glyd service install`, `uninstall`, `start`, `stop`, `restart` and `login on` or `off`, and `glyd update` other than `--check`, are refused: they are for you to do. `glyd service status` and `glyd doctor` work there as before.
- A question that you send in the first moment after Glyd Code opens, while its model is still loading, stays in the prompt with a line that says so, and is sent once the model is there, at the terminal and on the page. It was dropped without a word, or a box "Connect an integration" opened with nothing in it to choose.
- A model that you find by its name on Glyd Code's page can be stopped while it downloads, and gone on with, as those in the list can.
- When you turn on Glyd's background service from Glyd Code, the window goes over to it, so that there is one copy of the model for Glyd Code and your other apps. The answer that is being written is finished first, and you are told before you say yes that the model loads once more.
- The address of Glyd Code's model is kept by Glyd itself: Glyd Code, and the programs that it starts, are given none of Glyd's handles. The port is nobody else's until all of Glyd Code has ended, also where an OpenCode is opened by a script that ends before it. On Windows a connection to Glyd ends as Glyd closes it, whatever other programs it has started meanwhile, and a window whose `glyd` is ended by force ends with it.
- The head of an agent's, a command's or a skill's file is read as YAML or JSON. A file with another head is left out, and the chat names it.
- Glyd Code has *Health* among Glyd's settings, in the terminal (`/glyd`) and on the page (*Settings*, *Glyd*): whether everything that Glyd needs is fine on this computer, and what to look at where it is not, with a button where Glyd can mend it. It starts the background service, fetches its part for the graphics card, and goes on with a model's download that was cut off or removes what came of it. There too: updates, checked for, downloaded and installed; *Start when I log in*; and the latest lines of Glyd's log, without your messages and the answers. Each time Glyd says what it will do, and asks.
- A download that you stop in Glyd Code says how much of it is kept.
- A picture added to a long chat costs its own tokens. Before, all of the chat was read again at every step that brought a new one, a wait of many seconds in a chat with a coding agent.
- A project with long instructions (`AGENTS.md`, `CLAUDE.md`) gets a longer chat by itself, where this computer has the memory for it: `glyd code` says so in a line ("This project's instructions are long, so this chat uses 131,072 tokens"), and so does the chat length on the settings screen. A chat length that you chose stays as you chose it.
- With Glyd's background service, Glyd Code gives a model the same chat length as without it (up to 65,536 tokens, unless you set one), and so it does for the apps you connected. An open window keeps its model in memory, and closing it leaves the service and the models of your other apps alone.
- Where the background service stops while Glyd Code is open, the window goes on with a service of its own, and an answer that was cut off is asked for again.
- `/api/show` on the background service no longer loads a model to describe it. Programs that list the models of an Ollama server ask it for each one.
- The words of Glyd's settings, of *Your models*, of downloads, of the side panel and of *Find the best settings for this computer* in Glyd Code are plainer, in the terminal and on the page.
- While Glyd Code's agent waits for a command, it says which one is running and for how long, in the terminal and on the page, with a way to stop that command: `ctrl+x k`, or the *Stop* button. The agent then goes on.
- On the page, a long model name no longer squeezes the words beside it in the settings, a download that ended in another window is shown as ended, under *Your models* and in *Health*, and a search for "more models" finds the list of them first.
- A search in Glyd Code's settings on the page ends on the setting that it found, also where the list of your models is long.
- A file that your settings name by a path beside themselves, such as a chat template, is the same file after you change a setting, also where the settings file is a link.
- Settings for all models that a model's server uses now reach the models that `glyd service` and `glyd code` start, from the settings screen, the settings file and the variables alike: the computer's memory that is left free (`host_margin`) and that a large model may use (`host_memory`), what is written down of each request (`access_log`, `enable_log_requests`, `enable_log_outputs`, `max_log_len`), and what one computer may have on its way at once (`max_body_bytes_per_address`). They were saved and shown, and did nothing there. The service itself now takes `metrics_no_auth`, `ollama_port`, `min_read_rate` and `write_deadline_max`, and with `access_log` writes a line for each request that it answers without a model.
- Glyd Code's settings no longer show what does nothing in its own window, such as the port and the certificates of Glyd's background service.
- *Exactly repeatable answers* is refused, with the reason, where a model runs on the processor or on a Mac: saved there, it kept Glyd Code from starting.
- In Glyd Code's settings, a setting that can't be changed there, such as the quality that the model's name gives, says so once and not twice.
- `glyd serve --share-weights` on the processor or on a Mac's GPU is refused at the start, with what to do instead: only a server on an NVIDIA GPU gives its model's files to other computers. Before, it started and gave none. A server on the processor can read its weights from one that shares.
- Glyd runs on a computer with little memory: it keeps a quarter of the memory for the system where that is less than 6 GiB, as on a Mac with 8 GB, where nothing but the smallest models loaded. `--host-margin`, or `glyd config set host_margin GIB` for `glyd code` and the service, says another amount.
- `glyd code NAME` says that a model does not fit this computer before it downloads it, with what it needs and what helps. Before, it downloaded all of it first, and then spoke of a service, a worker and an exit status.
- Glyd breaks its lines at the width of the window on a Mac and on Windows too.
- `glyd code --web` on Windows opens no browser there where it is run over SSH.
- One step without thinking in a chat keeps what the chat has in the cache, with a model whose template writes the effort as one word in its first line.
- The icon in the system tray on Linux uses version 6.12 of its D-Bus library (zbus), in which a service no longer stops answering by a deadlock (RUSTSEC-2026-0752).
- The key that weights are shared under (`GLYD_WEIGHTS_KEY`, with `--share-weights` and `glyd broker`) is proved by both sides for each request, and sent by neither. What a server or a broker answers is held to its proof byte for byte before anything is made of it, over plain http too.
- That key has 16 characters or more now: a server that shares, a broker and a computer that reads are refused with a shorter one at the start, with the line that makes one, `openssl rand -hex 32`. Give the new key to all of them.
- A server that shares its weights, and a broker, answer one that asks for them at an address of their own: the one the connection has, or those of `--weights-address`, which `glyd broker` has now too and which takes several, with commas between them. One that others reach through a mapped port or a load balancer needs that flag, and says so with the value to give. The Helm chart sets it to the Service's names.
- A computer that has the key reads weights only from servers that ask for it. One that shares on its own address with no key is read from where `GLYD_WEIGHTS_KEY` is left out on the reading side too.
- Update the broker and the servers that share first, and the computers that read last. Servers and brokers of this version still serve a reader of Glyd 0.49.0 or older, which sends the key itself, and name it once in their log; the next version of Glyd refuses it. A reader of this version sends nothing to an older server, says so, and reads the model from its own place.
- An update on Windows that is cut off, by a power cut or a program that ends it, leaves the Glyd that was there, which updates again. Its files were copied into place one after the other, and for some seconds there was no `glyd.exe`. This holds for updates from this version on. Where an earlier version's update was cut off so, the icon (`glyd tray`) puts the old one back when it starts, and the installer brings a new one.
- A download that was stopped goes on where it was: until now each 32 MB piece that was not whole began again, which of a small model was nearly all of it.
- Where the Hub does not accept your Hugging Face token, `glyd pull`, `glyd fit` and `glyd code NAME` say so beside the model's name, and what helps: a new login changes nothing while `HF_TOKEN` is set, which `glyd login` says too. Where `HF_ENDPOINT` names another Hub, the words name it, and a password in that address is in no word, log or answer.
- A GGUF model in parts that lie in a folder of their own is no longer listed as downloaded after its first part, and is shown with its quantization. Offline, `glyd run ORG/NAME:Q4_K_M` of a file that is half here says so, with the command for the rest.
- On the page, a question that you send in the first moments, before the page knows its folder, is answered. The page tried it again and again, and said "server error".
- Glyd Code sends what you write to another provider only when you chose it: in `/models`, or for an agent in your own settings. The agents and commands that a project brings
  work on the chat's model, and a line in the chat says where the project names another provider's model for one. With a project whose settings turn Glyd off, or change the way
  to its model, nothing is sent, and Glyd Code says why. A provider that a project brings has "(this project's)" after its name in the list of models. Before anything goes
  there, each chat asks you in a window that says which provider and model it is, that the project brings it, and the address that it goes to. Another address is asked about
  anew. No rule of yours or of the project's answers that window, and no is the first answer in the terminal. Without your yes nothing is sent, and `glyd code -- run` sends
  nothing there. Such a provider works with the packages `openai-compatible` and `anthropic-compatible`. One that needs a key of yours, or works with another package, stands in
  your own settings, `~/.config/glyd/code/opencode.json`; where only the project names it, Glyd Code says which key it asks for and shows the lines to put there.
- `glyd code` opens on a slow or very busy computer too: Glyd Code has up to 50 seconds to get ready, and starts as soon as it is. It had five, and where they were not enough `glyd code`
  did not open and said that Glyd's model is not in the program's list.
- On Windows, Glyd Code is put in its place after the download also where a virus scanner looks into the new program at that moment: Glyd waits for it, up to a minute.
  It could end with "Access is denied", and the next `glyd code` asked for the download again.

## v0.49.0 — 2026-12-31

- What you set for a model in Glyd Code holds when the model loads again: chat length, people at once, thinking, guessing ahead, compressed chat memory, how long it stays. For a model that was downloaded ready-made the choice was kept in the settings file since 0.48.0, but taken only once Glyd was started again. One model has one set of settings now, by whatever name it is called, and a model of your own has those of the one it is made from.
- `glyd code` asks about a first model as soon as the one it offers is known to run well here, as `glyd` does. `m` shows the others, which are looked at meanwhile.
- Where the Hugging Face Hub takes no more requests from a connection for a while, does not answer, or cannot be reached, `glyd` and `glyd code` offer what they know by then, or say what is wrong and when to try again. Before, they said that no model fits, or to check the network, or waited.
- A model that is downloaded after the first question of `glyd` is the one that the Hub has at that moment. Before, it could be as it was up to ten minutes earlier.
- While Glyd Code has the terminal, `glyd` writes nothing across its screen: opening the list of models drew "looking at how ... runs here" over it. What `glyd` says meanwhile is in its log.
- Glyd Code says what to do where a project's instructions (`AGENTS.md`) are too long for the chat: pick a longer chat length or shorten the file. Until now it ended in words about a "compaction request".
- Glyd's settings on Glyd Code's page are there after a reload, in a second tab and in a tab that is opened again. The browser answered with a copy of the page that it had kept, from which Glyd takes no settings. It keeps none now, and a browser that has one from an earlier version lets it go the next time the page is opened.
- A chat at the terminal no longer has a line of the engine's start behind its prompt, for models that keep a state for each guess (LFM3).
- A model's first download that was stopped goes on: `glyd code` started again downloads the rest. Until now it took the part for the whole model, and each start ended in an error until `glyd pull` was run. `glyd ls` lists such a model apart, with what the download goes on from and the command for the rest, which names the file where one GGUF file of several was chosen. It is in no list that a model is chosen from.
- Glyd's settings in Glyd Code have every key of the config file that a person at a computer may want, in groups under *All settings*, each with one plain line on what it does and when to change it; the first screen keeps the few that everybody uses, and a search finds them all. What lets others do more, or keeps what people write, says so and asks first. *All back to the default* undoes everything, once you have said yes.
- Glyd Code shows how fast an answer is written: beside it while the model writes, thinking included, in the line under it once it is done, and in the side panel. It is counted from the first token to the last, by the engine's own count while it runs, and nothing is shown where it cannot be told. A setting turns it off, in the terminal (`/settings`, *Session*, *Speed of an answer*) and on the page (*Settings*, *Preferences*, *Timeline*).
- A model that you choose to download inside Glyd Code is downloaded, from the list of models in the terminal and from the page. Your yes is good for that one download, of the size you were shown; a program that asks Glyd for a model still needs *Programs may download models*. *Use it* then has the conversation go on with the new model, and so does a model that you choose in Glyd's settings on the page.
- `glyd` with nothing after it, at a terminal, opens a chat: with the model of the last time, or, where none is here, with one that this computer runs well, after one question that says its size and its speed. `glyd help` lists the commands, and so does `glyd` alone in a script.
- The first question comes as soon as one model is known to run well here; `m` shows the others, which are looked at meanwhile. Before, nine models were looked at before anything was asked.
- `glyd ls --all` says the size of each model that is not downloaded, whether it fits this computer and about how fast it is.
- The questions about a download are broken between words, never in the middle of a path.
- `glyd fit` answers sooner for a model that is not on this computer: it asks the Hub for the model's list of files once, where it asked for the same list again and again.
- The model that `glyd code` and `glyd run` offer is no longer said to run in the computer's memory where all it computes with is on the graphics card and a table that it reads a few rows of is not (Qwen 4).
- `glyd fit` answers sooner for a release with many experts stored in 8 bits (GLM 5.3 Flash, DeepSeek V4 Flash): it described the same model from its config again and again.
- `glyd fit` and `glyd ls --all` say a nearer speed for Qwen 4 and for Gemma 4 E2B and E4B, which read a few rows of a large table for each token: the whole table is no longer counted as read.
- Gemma 4 E2B and E4B at wren keep their attention and their embedding at six bits where the GPU has the room for it, and all of the model at four bits where it has not. `glyd fit` says which.
- `gemma4:e4b` and `gemma4:e2b` are short names now: `glyd run gemma4:e4b`.
- A Q4_K_M GGUF file that runs as it is replies faster on an NVIDIA L4 and an RTX A6000: its Q4_K and Q6_K blocks have a product of their own for the few rows of a reply's step, which reads them at the pace of the card's memory and multiplies by the file's values without rounding them. Other GPUs keep the product they had.
- A quantized GGUF file named with no level runs on an NVIDIA GPU as it is: its large matrices are held as the file has them, so it takes about the file's size of the GPU's memory and starts without packing anything. The k-quants Q2_K to Q6_K, Q4_0, Q8_0, Q2_0 and the IQ4, IQ3 and IQ2 types are held, mixed as a file mixes them. The start and `glyd fit FILE.gguf` say what is held, what is unpacked to 16 bits and why, and the memory of each. A file named with a level (`FILE.gguf:kestrel`) is packed at that level.
- Glyd Code is built on OpenCode 2.7.0: helpers wait for their background work before they report, a shortened conversation keeps its running jobs and helpers, long conversations are quicker, and *Revert (keep files)* takes a message back without touching your files. The model still reads a web page as clean text, a tool that OpenCode took out.
- A script of Glyd Code's agent that wants to use the program itself, to open a conversation, to plan work or to read your providers, asks you each time, whatever your rules allow. A conversation that a script opens may do no more than the one it came from.
- Before Glyd Code changes the file that your conversations are in, it makes a copy beside it, once, and says where.
- Glyd Code finds the best settings for a model on your computer: *Find the best for this computer* in Glyd's settings, in the terminal and on the page. It tries other settings, shows how fast each was, and writes only what you choose.
- `glyd tune` also tries the model with its chat memory compressed, where the plan says that a longer chat fits with it.
- *Compress chat memory* in Glyd's settings of Glyd Code is under *Memory and graphics cards*, one of the groups of *All settings*; it was under *More*.
- `glyd serve MODEL --users 1` guesses ahead by the reply's own text for models with short-convolution layers and no experts, LFM3 among them, as it did for several users. The plan keeps room for the
  model's states after each guess, beside the whole context. Before, the start said "Not drafted: this model cannot take a wrong guess back".
- The page of Glyd Code downloads models too: *Get more models for this computer*, at the foot of the list of models and in *Settings*, *Glyd*, lists those that this computer runs, with the size, the time and where they run. Each stands there as soon as it is found, and those of the last time at once. A download begins when you say so, shows how far it is, stops and goes on, and goes on by itself when the page is closed.
- Glyd Code calls the models of this computer by plain names, such as "Qwen 4 35B, high quality", with the name that commands take beside it, in the terminal and on the page.
- The page of Glyd Code is easier to begin with: the box waits until the model and the folder are known, three things to try stand under it, thinking says what it is and stands beside a model's name as *thinks: medium*, the controls have Glyd's colours, and the settings begin with Glyd's own page and give the rest a plain line each.
- Glyd Code no longer ends with an error, or shortens the conversation early, because a prompt and the longest reply it may ask for do not fit the context together: the reply gets the room that is left, 1,024 tokens at the least. The server does this for any client that sends the new field `fit_max_tokens`.
- *Room for each answer* in Glyd's settings of Glyd Code, under *Answers*: the most tokens of one answer, its thinking counted in. It is automatic where you set none, holds from the next answer on, and nothing loads again for it. One that leaves the conversation too little is refused with the most that does. `reply_room` in the config file and `glyd code --reply-room N` set the same.
- `glyd tune`, and *Find the best for this computer* in Glyd Code, call a setup the best only where it keeps the whole chat length and all the places you have. What is faster for less of them stands below with what it costs, such as "13% faster, half the chat length", and is never the answer that is suggested. Where nothing is faster at your chat length it says so, and the first answer is to keep your settings.
- *Your models* in Glyd's settings of Glyd Code, in the terminal and on the page: what is on this computer and what each takes; load one into memory, take it out, keep it there, or remove it, with the room that frees said first. *Find a model by its name* takes a name from Hugging Face or the address of its page, and says whether and how it runs here before anything is downloaded. *Make your own* puts a name over a model that is here, with words that it is told each time, its way of writing, or an adapter.

## v0.48.0 — 2026-12-31

- `glyd bench MODEL` and `glyd quality MODEL` start their server with a key of its own, made for the run, so that no other program on the computer is answered by it. With `GLYD_API_KEY` set they no longer wait for a server that is already up.
- Glyd Code shows and changes Glyd's own settings, in the terminal (`/glyd`, or `/settings`, *Glyd*) and on the page (*Settings*, *Glyd*): the model's chat length (its context), its level, how many requests it answers at once, drafting, how long it stays loaded, whether it is always loaded, thinking and temperature, and what holds for all models. Each says which value holds and where it comes from. A value that does not fit this computer is refused with the nearest that does, and you are asked before the model is loaded again. A change of the settings file by the agent's tools, or by a command that names it, asks you each time.
- `glyd code` goes by your `users` and `keep_alive`, from the config file or the environment. Where you have set none, a model answers two requests at once and stays until its room is needed, as before.
- Glyd Code tells you when another program has changed Glyd's settings file, shows what is new line by line, and asks whether to keep it or to put it back. `glyd config keep` answers that in a terminal.
- A new setting that Glyd writes into the config file no longer lands between the comment above the next section and that section.
- `glyd config set KEY VALUE --model NAME` sets a key of a model's own section of the config file, and `glyd config unset KEY --model NAME` takes one out; the rest of the file stays as it is written.
- `no_draft` (`--no-draft`, `GLYD_NO_DRAFT`) is a key of the config file, for all models or for one.
- `glyd connect TOOL --check` says whether a coding agent will work with the server on this computer: the server, the key, the tool's own file, the context and one tool call sent as the tool sends it, a line for each with what mends it. For the tools that `--write` writes for.
- `glyd connect` finds a server with an API key on a computer where `glyd service` never ran: `glyd serve` with a key makes the account's secret, by which it proves itself before the key is sent.
- `glyd connect` finds the background service where it has an API key.
- A model's folder that has no chat template says so before it loads, with what to do: fetch the release whole, or give the template with `--chat-template FILE`.
- `glyd fit` gives no speed for a text diffusion model, in place of one worked out as if it wrote a token at a time.
- A request with tools to a model whose template writes a call as the function's name and then its arguments (LLaDA2.2) is refused with that reason.
- Gemma 4 E2B and E4B run on one NVIDIA GPU, for text and tool calls: from Google's files, from a GGUF, and from Ollama's folder (`glyd run ollama:gemma4`, whose `latest` is E4B). They were refused
  before. Each of their layers reads a table by token, of 4.7 and 5.6 GB in 16 bits, which stays at the release's own values at every level: it is on the GPU where the plan has room left for it, and
  otherwise in the computer's memory. `glyd fit` says which. Pictures and sound are refused, and so are several GPUs, a cluster and a Mac's GPU for these two sizes.
- A download waits and asks again where the computer has no free port for another connection, as when another program has opened very many. Before, it could end at once with `Only one usage of each socket address` on Windows or `Cannot assign requested address` on Linux.
- The KV cache's lossless 12-bit format is a setting like the others: `--kv lossless` for `glyd serve`, `glyd service` and `glyd fit`, `kv` in the config file, and `GLYD_KV` as before. Glyd Code shows it under *More* as *Compress chat memory*, with what it saves for your model as it is set, or why it is not for that model. It stays off unless you turn it on; while it is on the model does not draft. `glyd fit --kv lossless` says why where the plan keeps bf16. A value of `GLYD_KV` that is no format stops the start and is named; before, it was taken as bf16.
- A search in Glyd's settings finds every setting, also those under *More*, in the terminal and in the page's search of its settings.
- A model whose release sets a repetition penalty, as the LFM3 family does, has its replies guessed ahead by looking back in the text: the start said so, and no guess was made. The words are the same, and a reply that repeats much of what it was given is written faster.
- `model_folders` in the config file (`glyd config set model_folders /data/models`) names folders of your own with models in them: `glyd ls` lists what is there beside the models of Ollama, LM Studio and llama.cpp, and nothing in them is changed.
- `glyd run`, `glyd serve` and `glyd fit` take a model in LM Studio's, llama.cpp's or your own folders by the name of its file or folder. A Hub name that LM Studio has here already says so before it is downloaded.
- `glyd serve` keeps the context that its plan names for a model with recurrent states (the linear attention layers of Qwen 3.5 and Qwen 4, Mamba-2) on a GPU that the model nearly fills. The server keeps copies of a conversation's states, so that a prompt's beginning is not read again; where the card has no room for all of them beside one whole context, it keeps fewer, and the start says how many. Before, such a server ended after it had loaded the model.
- Glyd Code no longer stops in the middle of a task because the model spent a whole reply on thinking. The next step then writes with thinking off, or at its lowest where it cannot be turned off, and the one after it thinks as you chose. A reply has more room too: a quarter of the window, up to 32,000 tokens. That is 16,384 in a window of 65,536 (8,192 before) and 32,000 from 128,000 on (16,384 before), as far as the conversation leaves it. If a model still only thinks, Glyd Code says what you can do.
- `glyd tune MODEL` finds the settings that are fastest for a model on this computer by trying them: with drafting and without, at the chat lengths that suit it. It offers the fastest that keeps the quality, the chat length and the places you have, asks before it writes anything, and `--undo` takes it back.

## v0.47.0 — 2026-12-30

- `glyd cluster` takes two copies of a model for the same where they differ only in files that Glyd does not read, as when another tool downloaded one of them with its `.gitattributes`. A cluster that was saved with such a copy has to be set up once more with a new `--state-dir`.
- A machine of a `glyd cluster` that takes a model's files from the first one gets the chat template of a model that keeps it in `tokenizer-compat/`.
- `glyd fit --cluster` says how many requests the cluster holds at once and with how much context each, as `glyd cluster up` does in its plan.
- The guide has a page on a `glyd cluster` in Docker containers.
- `glyd cluster up` says READY once its API answers on that machine too, so a program that waits for the word can ask at once.
- `glyd cluster trace` tells where the time of a request on a cluster went: for each machine how long it waited for its input and for its turn, ran its layers and sent the result on. `--chrome FILE` writes every step for a browser's trace viewer, the cluster's page shows the same under Requests, and a program gets it at `/v1/cluster/traces`. The machine that coordinates shows every request; elsewhere, and to a program, a key shows its own. The last 50 requests are kept in memory; no word of a prompt or a reply is in them.
- `glyd cluster bench` measures a cluster with the loads of `glyd bench`, notes the machines and the layers each held beside the figures, and with `--compare` puts two results side by side.
- `glyd bench --eval tools` asks whether a model calls the tools it is given: 12 questions in each of the three forms agents speak, each held to one right outcome, with what was wrong in every wrong call. A suite that does not exist is refused before anything is measured.
- `glyd bench --against` takes a server's key from the variable that `--api-key-env` names.
- `glyd cluster`: on a model with recurrent states a conversation's next turn goes on shortly before the last answer where the client changed that answer or left its reasoning out. The machines keep each session's states a second time for it, and `glyd fit --cluster` and `glyd cluster up` count them. A question asked again in other words is read from its start on these models.
- `glyd-engine rangeworker`: `run_chunk` takes `mark` for a prompt's chunk, and `begin_session`'s `from` goes back to where the last one ended on a model with recurrent states.
- At the penguin level a server loads the draft head that a Qwen3.5, Qwen3.6, Qwen3.8, Qwen4 or Nemotron 3 release brings, where one GPU holds the whole model and has room for it: it guesses the next tokens for every user, and each is checked by the model before it is sent. `--no-draft` leaves it out.
- The README and the guide say which model families have had a release run whole on a GPU and which have been checked on small models of their layout only, and that the B200's kernels are built but have not run on one.
- A Gemma 4 checkpoint whose head is stored apart from its embedding runs, as GPTQ makes one where it quantizes the head too. It was refused before.
- The draft layer in a Qwen 4 GGUF is read, and guesses as the release's own draft head does. A copy already made of such a file is made again once.
- A GGUF file's weights are decoded as they are loaded: no 16-bit copy of them is written to the disk first (2 bytes a weight). The file has to stay where it is. A copy an earlier version made is still read, and `glyd rm` gives its room back.
- The first line of a start at penguin no longer calls the weights of a quantized GGUF file or checkpoint lossless: it says what the file holds, and that the model is as lossy as the file.
- A mixture of experts at a lossy level still has its experts packed at the first start: once, which can take minutes. The start says so and how much it writes before it begins, and, in a log too, how long it still takes.
- A symmetric GPTQ checkpoint that stores its zero points as they are, with no format named in its config, is decoded right. Its weights were read one step off before, and its answers made no sense. A symmetric GPTQ checkpoint decoded by an older version is decoded once more.
- A draft head, a small part of some models that guesses the next tokens, shortens a context you did not name to no less than 16,384 tokens a user, at every level: a GPU with a little more memory never has a clearly shorter context for it. Where the head is left out for this, the start and `glyd fit` say which `--context` makes room for it.
- A mixture-of-experts model answers one user faster on an NVIDIA RTX 6000 Ada: a card with the largest Ada chip is known by the chip, not by its name, and computes a step's experts in one launch. The replies are the same.
- One user's replies come faster still on an NVIDIA RTX 6000 Ada from a model with gated residual streams, Qwen 4's among them: each layer's mix of its streams is cut over all of the card's processors. Its sums differ in their last bits, so a reply may be worded differently than before.
- LLaDA2.2-mini, a text diffusion model, loads and answers on an NVIDIA GPU: its config was refused before. A text diffusion model that names no temperature of its own now takes the likeliest tokens, where it drew them at temperature 1. A level below 16 bits is refused before anything is packed.
- One user's reply that repeats its own text, such as a file given back with an edit, is copied up to 15 tokens a step beside a model's draft head, in place of 3. Each token is still checked by the model. A reply with nothing to copy can be a little slower.
- A text model's MLX checkpoint whose config carries an empty `vision_config` runs, as LFM's MLX releases do. It was refused before.
- A ModelOpt checkpoint that names each module's own form (`MIXED_PRECISION`), with matrices in NVFP4 and others in MXFP8, is decoded like the other NVFP4 checkpoints. It was refused before.
- A Gemma 4 E2B or E4B file from Ollama's folder is refused with the reason, its per-layer embeddings, and what to run in its place. It was refused with a list of tensor names before.
- `glyd pack MODEL OUT --level wren --parts mlp=wren,rest=kestrel` packs each kind of part of a model at a level of its own, with or without `--calibrate`; `glyd run` and `glyd serve` take the pack as any other.
- `glyd pack --parts` takes penguin for a kind of part: `--level wren --parts mlp=wren,rest=penguin` keeps everything but the experts and the feed-forwards at the release's own values.
- A mixture-of-experts model whose layers have a shared expert answers one user faster on an NVIDIA RTX 6000 Ada: the shared expert, its gate and its sum are computed in the launch of the layer's other experts. The replies are the same.
- A server of a model with an n-gram table (Qwen 4) stops at once on a computer whose processors are all busy: it could take 20 seconds and more after its last request had ended.
- Steps of 129 to 192 rows are faster on an H100 at four, five and six bits: their products run in tiles of 192 rows, where they took tiles of 256. The replies are the same to the bit.
- What a stopped run left in the cache of a 16-bit copy that was being made of a GGUF file or a quantized checkpoint is removed when the next model of that kind is first run.
- `glyd serve --users N` takes up to 128 requests at once on one GPU, where it stopped at 64. The plan counts the memory of every one of them, and where the GPU holds fewer it says how many; `glyd fit MODEL --users 128` says it before anything is loaded.
- `glyd serve --weights-dir` makes the account's secret where there is none. On a computer where `glyd service` had never run, no request for new weights could be made before.
- A mixture of experts is whole on the GPU by itself only where every user keeps at least 8,192 tokens of context. With less, its experts go to the computer's memory where they fit there: slower, with the longer context. The plan says which `--context` has the whole model on the GPU, which is faster.
- Qwen4 at the wren level: only the routed experts are in four bits, and everything else, which every token goes through, is in six. The model's answers are closer to the release's, for about half a GiB more of the GPU's memory. A GPU that has no room for that, or that would keep too short a context beside it, has the LM head and the embedding in four bits too, and one with less room still has all but a few small matrices in four. `glyd fit` says which it is, and the contexts at which it would be another. A pack made before stays as it was made; `glyd pack` makes one with everything but the experts in six.

## v0.46.2 — 2026-12-30

- The record that Glyd keeps of a checkpoint it reads where it lies is read only in a folder that Glyd made in its cache, and names a whole path on this computer. Glyd's own records are not downloaded with a model or taken along by a packed copy.
- The tray icon on Linux uses the D-Bus library's fixed release (RUSTSEC-2026-0740): before, a program of the same computer that may send to it could end its connection or make it use much memory.

## v0.46.1 — 2026-12-30

(v0.46.0 was tagged and never published: the page of Glyd Code had no recorded checksum. This is the same release with it.)

- A plain completion's `top_logprobs` lists the token itself beside the likeliest ones, as OpenAI's API and vLLM do, also where it is not one of them.
- The guide has a page with the commands to score a model with lm-evaluation-harness and Inspect, so you can check a level's quality with a tool you know.
- On an RTX 6000 Ada, the draft head of the Qwen 4 family chooses its guesses for one user among the first third of the vocabulary, which makes its passes shorter. Each guess is still checked by the model, and a text with many
  other tokens is guessed by the whole vocabulary.
- A model whose tables are read by rows from the computer's memory replies faster while they are still being read from the disk after a start: the passes of its draft head no longer gather rows they do not use.
- `glyd cluster up` asks far less of the disk before it shows the join code: a new cluster and the first machine's own part in it are saved in one step, with about a third of the synced writes. On a slow disk it says once that the disk is slow, waits for what is still being saved instead of ending, and a start that was cut short while it made the cluster's keys begins anew by itself. The cluster is still experimental.
- A mixture of experts whose experts are partly kept in the computer's memory starts sooner: the next layer's experts are read while the ones before are copied, and what the processor computes from is laid
  out beside the copy to pinned memory. A sleeping server of such a model wakes from the files it holds in memory.
- `/v1/glyd/info` says where a start's time went: `load.parts`, the seconds of each part of the last load or wake.
- `glyd connect aider`: the line it prints gives aider as much of the conversation's history as the server's context has room for (`--max-chat-history-tokens`), where aider shortens the history of a model it does not know from 1,024 tokens on.
- `glyd bench` measures goodput: with `--ttft-ms` and `--itl-ms` it counts the requests a second that met those targets, with percentiles, and `--rate` sends the requests at a rate by a seeded schedule (at random or in bursts) and finds the highest rate at which enough of them do. New loads made from a seed: chats of ShareGPT-like lengths (`talk`), agents that share their tools (`agent*8`), long prompts (`--suite long`) and batches (`--suite batch`).
- `glyd connect claude`: the lines give Claude Code the context the server runs with (`CLAUDE_CODE_MAX_CONTEXT_TOKENS`), where it takes a model it does not know for one of 1M tokens.
- `serve --exact-replies` reads images, and clips of audio where the model does: a request with a picture gets the same reply, tokens and log-probabilities, alone and beside other requests, on an NVIDIA GPU and on a Mac's. It also serves a model whose keys and values are in 12-bit pages (`GLYD_KV=lossless`).
- `glyd fit MODEL --fleet` says how many replicas a workload needs and on which of the GPU types on offer: the requests a second, the tokens of a request and the targets in; the replicas, the GPUs, the level and the users of each out, in text and `--json`. Each figure is said to be measured (a running server's capacity answer or a `glyd bench` result) or predicted, and no fleet is answered from a prediction outside what the planner's own runs cover. `--write-values FILE` writes the answer for the Helm chart, with the bounds of its autoscaling.
- A development build with kernels for `120f`, set to `GLYD_ENGINE_FP4=blocks`, keeps the matrices of an NVFP4 or MXFP4 release as released on a consumer
  Blackwell GPU and rounds each product's input to FP4, where the release's own config asks for it. It has not run on such a GPU yet, so releases decode those
  matrices to 16 bits as before.
- A development build set to `GLYD_ENGINE_GGUF=held` keeps a quantized GGUF's Q4_K, Q6_K, Q4_0 and Q8_0 blocks on an NVIDIA GPU at the file's own size, instead
  of decoding them to 16 bits. A held file takes less of the GPU's memory, and a reply may be worded differently from the decoded file's where two words are
  nearly as likely. Releases decode those files as before.
- `glyd mcp` gives a coding agent or a desktop app the models of this computer as tools, over the Model Context Protocol: list the models, ask one, embed texts and
  plan a model; with `--allow-start` load and unload one, with `--images FOLDER` send it a picture. In Claude Code: `claude mcp add glyd -- glyd mcp`. It opens no
  port and downloads nothing. New: not tried with a published client yet.
- A long session with a coding agent reads less again on models with recurrent layers: the place at the end of each question is kept in the prefix cache, so the next question goes on from there, where a long piece of work on the last one had pushed every earlier place out.
- The guide's pages for people who come from Ollama, llama.cpp and vLLM: `glyd bench` is given with the model it measures (`glyd bench MODEL`), and
  `glyd service restart` with the service it is for, the one that `glyd service install` set up.
- `glyd ls` lists the models that Ollama, LM Studio and llama.cpp keep on this computer, each with what to type for it or the reason Glyd does not run it, and `glyd run ollama:MODEL` (`serve`, `fit`) runs one of Ollama's from its own file, with nothing downloaded. Those programs' files are only read. `glyd ls --json` has them under `others`.
- The guide has a page each for people who come from Ollama, llama.cpp, LM Studio and vLLM: commands and flags side by side, where the models are, and what has no equivalent.
- The chat page, Glyd Code and the cluster's page have the look of the website: black on white, one green, and the name written Glyd.
- New, off by default: two `glyd serve` of one model on one computer can share its work, one reading the prompts (`--role prompts`), the other writing the answers (`--role answers`), with `--handover 127.0.0.1:PORT` saying where they meet. The prompt's KV blocks move between them as they are held, checked before use; where a prompt cannot be handed over, the writing server reads it itself (docs/serve-api.md).
- `glyd render --engine URL[,URL...]` serves the API of `glyd serve` with the model running in other processes: it needs no GPU, holds the tokenizer, the
  chat template and the readers of tool calls and reasoning, and sends token ids to engines started with the new `glyd serve MODEL --engine-api`. Both sides must be
  the same release. Images, audio and LoRA adapters are refused there for now (#597).
- The server can run a model's tool calls itself. List tool servers (Model Context Protocol, a program or an HTTP address) under `[mcp.servers.NAME]` in the
  config file and name the tools the model may call: `/v1/chat/completions` and `/v1/responses` run the calls, give the model the results and answer once, with
  each call told in the stream. Calls, time and bytes are bounded for each request. New, and off unless the file has the section.
- New and experimental, off by default: `glyd serve` can put every layer of a model across the GPUs of several Linux machines, gathered with NCCL (`--group-leader`, `--group-size`, `--group-rank`, `--group-secret`, `--group-interface`). The machines talk over TLS with keys made of a secret file they share; NCCL's own traffic is not encrypted and belongs on a private network. It has not been run on two machines yet.
- `POST /v1/audio/transcriptions` and `/v1/audio/translations`: a model that reads audio (the Muse Spark family) writes down the speech of a WAV, FLAC, MP3, Ogg, M4A or AAC file of up to ten minutes, whole or streamed, as OpenAI's clients ask for it. Not run with a release on a GPU yet.
- Text diffusion models: a block step beside the token step, for `glyd run` and `glyd serve`, with LLaDA2 as its first family (16-bit, one NVIDIA
  GPU). A block of tokens is written over several passes and streamed when it is settled. It has not been run on a GPU yet, and `glyd supports`
  does not list it. What a block step does not take (grammars, log-probabilities, penalties, draft models, the lossy levels and others) is
  refused by name (docs/serve-api.md, Text diffusion models).
- A text model saved out of its vision-language release, its `config.json` the text model's alone and its tensors still named `model.language_model.*`, is planned, packed and run.
- `glyd serve MODEL --weights-dir DIR` (new, off by default) replaces the served model's weights while the server runs: `POST /v1/glyd/update_weights` loads another set of the same model from a directory under DIR, checked against the served one first, and `POST /v1/glyd/pause` and `/resume` pause the server. Replies then carry `weight_version`. For a model whole on one NVIDIA GPU.
- New and experimental, off by default: in a group of machines, `glyd serve --wide-experts` keeps the experts of a mixture of experts whole, each GPU some of a layer's, with copies of the busiest (`--expert-copies N`) placed by a file of counts the leader keeps (`--expert-counts FILE`). `glyd fit MODEL --collectives nccl --wide-experts` counts the memory. It has not been run on two GPUs or two machines yet.

## v0.45.1 — 2026-12-29

- GGUF repos that name their files `UD-Q4_K_XL`, `GSQ-RCO-Q3_K` and the like run by those names (`glyd run ORG/NAME-GGUF:UD-Q4_K_XL`), a repo that keeps
  Qwen 4's n-gram table once for all its files is read whole, a draft head beside a model is no longer taken for the model, and `glyd fit` plans Muse Glimmer's
  GGUF files before they are downloaded.
- GGUF files with Q2_0 or Q1_0 tensors are read.
- `glyd service --allowed-origins LIST` answers the pages it names with CORS headers, its own answers and its models', as `glyd serve` does.

## v0.45.0 — 2026-12-29

- `glyd fit`, `glyd run` and `glyd serve` plan a model cut over several GPUs with what each GPU holds: the room an image takes is kept on the first GPU alone, and matrices that go with a layer on the GPU
  of that layer. The embedding is counted with the first GPU and the head with the last, an embedding that is the head too with both. A model that reads images, or one with gated mixes, has more room on the GPUs after the first.
- The chat in the terminal shows no speed line under an answer until `/speed` asks for it. A chat that a script drives through a pipe prints the line as before.
- `install.sh --uninstall` also takes out the folders that it leaves empty, and says where Glyd Code's conversations stay.
- `glyd cluster up --standby` takes several machines, `--standby 2,4`, or `any`. Each named machine is given a copy of the first machine's part in the cluster, its keys included, and where the machine that coordinates is lost one of them goes on in its place, then the next, as long as more than half of the machines are left: a cluster of three goes on after one loss, one of five after two in turn. More may be named when `up` is started again. A machine that was taken out of the cluster does not come back where another goes on, and a standby that most machines do not follow stands by again without moving a layer. Only machines the operator names hold the keys, as before, and only a worker's word counts for which coordinator a cluster follows. The cluster is still experimental.
- Update Glyd on all machines of a cluster together. One left on another release is refused, and the first machine's screen says which release it runs itself.
- `glyd cluster fetch MODEL` downloads a model to the cluster's machines, each from the Hub for itself; `cancel` ends that, `delete` removes the files that the cluster downloaded, after a question, and leaves a model that a machine's user had, and `run --fetch` downloads what a model still lacks before it runs. `glyd cluster ps` says how far each machine is. Nothing is downloaded without one of these words, and a machine looks again whether a model is served right before it deletes its files.
- `glyd-engine fetch MODEL --revision R` downloads a model as it is at a commit, a branch or a tag.
- `glyd cluster leave` works with no option on a machine that joined a cluster: its `join` ends, the machine that coordinates says that it left, and both print the command that takes it off the cluster's list. The model's files stay, with their size and folder named, and the next `join` starts anew with a new key that is let in like any other. `glyd cluster up --machines N` refuses a model that one GPU holds before it downloads it, and a machine whose GPU holds the model is told so before it is let in. The cluster is still experimental.
- `glyd cluster run MODEL` starts another model on the machines of a cluster beside the one it was started with, `glyd cluster ps` says how each stands, and `glyd cluster stop MODEL` ends one. A model that finds too little memory waits and says what is missing; what was asked for runs again after a restart. The machines need its files already.
- The key that `glyd cluster up` writes is for every model of a cluster made with this release. `glyd cluster key MODEL` makes one for a single model, to give to others. A cluster made with an older release keeps its key for one model until `glyd cluster widen-key` is confirmed.
- Machines of a `glyd cluster` that start again at one moment, with a new plan or after another machine took over, come in side by side, and each starts its part once. The cluster is still experimental.
- A Mac's GPU runs compressed attention, experts chosen by a table or read by several layers, up to 4,096 experts, normalized blocks, and the other kinds that the DeepSeek, ERNIE, Dory, LongCat and Intern models and the larger Inkling ones are made of. Models that need them ran on the processor before.
- `glyd connect` has the lines for Codex CLI, Qwen Code, Kilo Code, Cline, Goose, Pi, Hermes Agent and aider. `glyd connect TOOL --write` puts them into the
  tool's own file: it shows what changes, leaves your other settings and your default model as they are, keeps the file as it was beside it, and writes no key.
- `/v1/responses` takes functions in a `namespace`, as Codex CLI sends its own: a call of one comes back with its name and its namespace.
- An MLX checkpoint made by mlx-vlm reads images where its vision tower is its release's tensor for tensor: the tower is read under the release's names, its convolutions turned back to the release's order. A tower that is not is left unread, as before, and `run` says so.
- A Mac's GPU reads images: a model's vision tower runs there beside its text, at every level, through every API that takes an image. Clips of audio are refused there, in words.
- A Mac's GPU runs attention over the keys an indexer picks, residual streams, n-gram memories, relative-position attention with convolutions of its keys and values, and the other kinds that the newest Qwen, Mistral, GLM, Kimi, MiniMax and Hunyuan models are made of. Models that need them ran on the processor before.
- On Windows `glyd fit` says in one line what a model takes of Windows' memory for programs (RAM and page file together, which what it puts on the graphics card counts in too), what is free of
  it, and what the page file has to grow by or what is missing (`windows_memory` in `--json`). The model that `glyd`, `glyd chat` and `glyd code` offer for a download, and the size a family's name
  takes, are ones this memory has room for.
- `dry_penalty_last_n` and `repeat_last_n` take a number of any size: one past the conversation means all of it.
- An MLX checkpoint of the Qwen3.5 layout is unpacked to 16 bits throughout, its norms too, and so runs on an NVIDIA GPU where its model reads images. A copy that an earlier release unpacked is made again.

## v0.44.1 — 2026-12-29

- On a Mac, and on a computer without a GPU, a model that comes already compressed (Nemotron 3.5 Lightning, for one) also loads through the background service and in `glyd code`. In 0.44.0 it stopped there with "packing … stopped"; `glyd run` with the model's name worked.
- On Windows, `glyd run` and `glyd serve` check before a model loads that Windows has room for it: what a model takes of the graphics card counts in Windows' memory for programs (RAM and page
  file together) as well. Where the page file has to grow, glyd gives it time to; where the room cannot be had, the load is refused in one sentence with what is missing and the fix. `glyd doctor` says
  the limit, what is free of it, and where a page file set by hand is too small for the card.
- `glyd update` and `glyd code` take a folder as Windows writes it in `GLYD_RELEASE_URL` (`C:\dir`), as `install.ps1` does. What is taken from it is checked as before.

## v0.44.0 — 2026-12-28

- `--draft DIR` takes a block draft model beside the other families that load whole on one GPU too: models with experts, with recurrent states, with several residual streams and Gemma 4 too, where it was other dense models alone. Beside a Llama, Mistral, Qwen2 or Qwen3 model without experts it is not loaded yet, at any level: the plan and the start say so, where they said nothing. A model whose layers leave nothing such a draft model can read is refused with it, and the start says why. Beside a model that has a draft head of its own the draft model named guesses in that head's place.
- DSpark draft models released on their own are run: a block that is causal, whose every guess also depends on the guess before it (their Markov head), with attention sinks. A draft model stored in one of the quantized forms Glyd reads for models (NVFP4 among them) is read as such a model is.
- Beside a model with recurrent states at most seven of a block's guesses are checked for each user in a step; the rest of the rules are the same.
- A draft model's own rows of the embedding are read. Some releases hold a copy of the model's embedding that differs in one row, the mask token's, which every open place of a block begins from; their config says that the embedding was not trained, and the model's row was read in its place. The copy is held to the model's table row by row now, whatever the config says, and the rows that differ are used as the draft model's own. A draft model that keeps that row in a file of its own (`mask_embedding.pt`) is refused by the file's name. A draft model with a head of its own is run where that head is the model's, and refused by name where it is not. The start says how many rows are the draft model's own, and names the tensors of its files that are not read.
- A block draft model whose rows read only those before them runs as many rows of a block as the guesses that are asked of it, and a pass for fewer guesses has a time of its own when their number is chosen. One whose rows read each other in both directions runs whole blocks, as it was trained.
- `--draft DIR` takes a block draft model (DFlash and DFlash 2), a small model of its own that guesses a whole block of tokens in one pass from what the served model leaves after some of its layers. It guesses for every user of a server whose model one GPU holds whole. Every token is still the model's own choice, greedy or with a seed: a guess is checked by the model before it is sent.
- The draft model always runs the whole block it was trained with. How many of its guesses the model then checks for each user follows from how many of that user's were kept, how many of everybody's were, and the measured time of the steps. A step has room for 256 rows, a whole block for each of 16 users, and takes as many of them as pay for their time. A greedy reply may then be worded differently from the one without a draft model, as it may beside many other users, because the GPU adds the same numbers in another order in larger steps. `--draft-tokens N` sets the most guesses for a user.
- A reply with guesses goes on to the last place of its context; before, it could end in an error there.
- A block of guesses is made only where all of it fits the context; before the end of the context the reply goes on without guesses. The draft head DeepSeek's models bring, which guesses in blocks too, keeps to the same rule.
- The start says how much memory the draft model takes, and leaves it out, with the reason, where there is no room for it beside the context or where it cannot guess for several users (`--exact-replies` among them).
- On an H100 a server with a block draft model (`--draft DIR`) no longer waits for a step to end before it starts the next guesses, and makes those of all its users together: a step's tokens are sent while the next guesses are still being made. The replies and the guesses are the same as before, except that a reply stops guessing a few tokens sooner before the end of its context.
- With a draft model that guesses in blocks, `glyd serve` tries another length of block by turns with the one it keeps, so that the text of the moment does not decide which is kept. Replies are the same as before.
- A coding agent's new session starts from the instructions and tools the server has already read: the line that Claude Code writes before its system prompt, which is another in each session, is no longer read as part of the prompt.
- `/v1/messages` takes a system message in the middle of a conversation, as Claude Code sends one at the start of each session; it was refused with 400, and the client asked again without it.
- A server makes a conversation's text into tokens once, not again at every turn: the pieces of a chat's prompt it read before are looked up, and only what the new turn adds is tokenized. The tokens are the same. The pieces take up to 64 MB of the computer's memory, and a request with a `cache_salt` finds only its own. A model whose tokenizer has no token that a text can be cut after, or one that marks the beginning of a text alone, has its prompts tokenized whole as before.
- A server that guesses ahead with a draft head looks the next tokens up in the request's own conversation as well, and runs whichever guess is worth more: a reply that writes parts of its prompt out again (a file with a change in it) is guessed up to seven tokens at a time.
- On an H100 a prompt's pass through the gated delta rule (Qwen) leaves out the products with zeros and asks for each chunk of 64 tokens while the one before is worked on. Replies do not change.
- A download at the terminal says how much is there from the start, and how long the rest takes once its pace is known, after about eight seconds. It said hours in the first second, and again after the connection had stood still. What a stopped download had fetched already is no longer counted as its speed when it goes on.
- With a draft model that guesses in blocks, an H100 starts the attention of a layer with a window only for the first row of each block, where it started it for every row. Replies do not change.
- A server of a Qwen4 model guesses ahead with the release's own draft head, for all its users at once. A guess is checked by the model before it is sent, so every reply of one request alone, and of as many at once as keep a step within 16 tokens, is the one it would be without the head, token for token, greedy or with a seed. The head is packed from the release as the server starts; a copy saved without it runs without it, and the start says so. It is loaded only where there is room beside the context, by the same rule as the other models' heads, and `--no-draft` leaves it out.
- A draft head or draft model is no longer left because the plain steps it is held to were timed too short: where the first of them were seen to land late, they are timed again until they agree. A draft model that guesses in blocks is not left before each length of block had its try, and one that was left finds its way back while a full server's requests come one by one.
- A server whose draft head or draft model did not pay for its requests at some number of users tries it once by itself at each larger number above 16, and keeps it there if it pays. Before, the answer at the smaller number stood for every larger one until the next try.
- A server of more than 16 users says at its start that it does not load the draft model that comes with the model (Gemma 4's), and how many users have it. The guide said that a server with such a draft model runs one request at a time: it does not.
- The line that names the draft model a reply is drafted with names its repo: it was made from the pack's own shorter name, and no such repo is there.
- A draft model that guesses in blocks (`--draft DIR`) makes its guesses with fewer launches: a layer's queries, keys and values are one product, those of the context another for all layers, and the candidates of a guess are found in one reading of its logits. On an H100-class GPU the rows of a block also read their conversation's keys and values once for all of them. Replies are the same as before, for every guess is checked by the model.
- A draft model that guesses in blocks (`--draft DIR`) no longer runs a whole one after every step: `glyd serve` finds the length of block that makes the most tokens in its time from the rounds themselves, for each number of users, and tries the other lengths again now and then. Replies are the same as before, for every guess is checked by the model.
- On an H100 the passes in which a draft model or a draft head guesses for a few users at once (17 to 64 rows) are made by the engine's own matrix products, the LM head's among them, by every model packed at four, five or six bits. The model checks each guess as before, but the guesses can be others, and so a step can have more or fewer rows; with `--exact-replies` nothing changes.
- A sampled request that names no `seed` keeps more of the tokens that a draft head or a draft model guesses for it: a guess is kept with the chance that the model's probabilities give it over the drafter's, and where it is not, a token drawn from what is left of the model's takes its place. Every token is as likely as in a reply with no guesses. A request that names a `seed`, or has one from the server's defaults, gets that seed's reply, as before.
- A server whose model guesses ahead with its own draft head chooses the number of guesses anew once it is no longer busy. Before, a server that had been busy stayed at the number it had chosen for many users, and gave one user fewer guesses than would have paid.
- On an H100 the scores of a step of more than 64 tokens are computed up to 128 tokens at a time, not 64, by every model packed at four, five or six bits. A greedy reply can be worded differently there, because the last bits of its scores differ from before; with `--exact-replies` nothing changes.
- On an H100 the scores of a step of 17 to 64 tokens are computed by the kernel that the layers' products have there, by every model packed at four, five or six bits. A greedy reply can be worded differently there, because the last bits of its scores differ from before; with `--exact-replies` nothing changes.
- With a draft model, or a model's own draft head, `glyd serve` prices a step past 64 rows that it has not run by what its own steps took, not by one number for every GPU. Whether a server ever tried the larger steps could be a matter of chance. Replies are the same as before.
- Models with gated residual streams (Qwen), packed at four, five or six bits, multiply by the small matrices of that mix as the release has them on an H100, in 16 bits: they were rounded to the level's codes as the model was loaded. A greedy reply can be worded differently there, because its scores are made with other values than before; with `--exact-replies` nothing changes.
- Qwen models that mix several streams before each layer: on a GeForce RTX 4080 SUPER, 4090 or 4090 D too that mix runs on all of the GPU's processors at once, for up to 64 tokens in a step. The last bits of their scores differ from before there; `--exact-replies` computes them as before.
- Models with gated residual streams (Qwen) keep the small matrices of that mix unpacked beside the packed ones on an H100, a part of the GPU's memory that `glyd fit` counts. A greedy reply can be worded differently there, because the last bits of its scores differ from before; `--exact-replies` keeps none and changes nothing.
- Prompts of models with gated residual streams (Qwen) on an H100: from 65 tokens on, a layer's gates are no longer written to memory and read again, and the weights of its output are made on the way. A greedy reply can be worded differently there, because the last bits of its scores differ from before; with `--exact-replies` nothing changes.
- Qwen models that mix several streams before each layer run that mix on all of an H100's processors at once, for up to 64 tokens in a step. A greedy reply can be worded differently there, because the last bits of its scores differ from before; `--exact-replies` computes them as before.
- Prompts are read faster on an L40S: a prompt's attention copies its next tile of keys while it multiplies the one before. An H100 has that attention too. A greedy reply can be worded differently on these cards, because the last bits of its scores differ from before; on an H100 `--exact-replies` computes them as before.
- Models with Mamba-2 layers on an H100 or L40S: the first tokens after a prompt are read from a more exact state.
- A prompt's last layer runs for the rows whose scores are read alone, once every row has left its keys, values and recurrent state there; the others do no more work. The first token of a reply can differ from the one before in its last bits, as with any change of a pass's length; `--exact-replies` keeps every row to the end.
- A prompt's norms take less time on every NVIDIA GPU: a thread makes eight values of a row where it made one, so a processor has many rows in work at once where it had room for two. Replies keep every bit.
- On an H100 a server reads a long prompt in fewer pieces: up to 2,048 tokens of each at a time, for the models with a sliding window too, where the memory for that leaves every user the same context, and as many beside other replies as when it is alone. `glyd fit` and the server's start say how many. A pass that also writes replies takes at most 4,096 tokens of prompts, so that no reply waits for more.
- A prompt's queries, keys and values are normed, turned and stored in less time on every NVIDIA GPU: a thread makes eight values where it made two, and several heads share a block. Replies keep every bit.
- On an H100 the largest products of a prompt's pass of more than 176 tokens read the pass once for twice the outputs. A greedy reply can be worded differently there, because the last bits of a long prompt's sums differ from before.
- Models with Mamba-2 layers (Nemotron) read a prompt of more than 128 tokens on an H100 with all of its chunks at once in their recurrent layers, where they went through them in turn. A greedy reply can be worded differently there, because the last bits of its scores differ from before; with `--exact-replies` nothing changes.
- Models with Mamba-2 layers (Nemotron 3 and 3.5) read a prompt faster on an L40S and an H100 and the other cards of their generations, the L4 and GeForce apart: the recurrent layers' scan runs in one launch, its products on the tensor cores, where it took five. A reply's own tokens are computed as before. A prompt's scores differ from the release before in their last bits on these cards, so a greedy reply can differ too; on the real model they are as close to the full-precision model's as they were. Other cards keep the five launches until both ways are timed there.
- On an H100 the products of a prompt's pass of more than 176 tokens make each weight once for twice the tokens where that is as good a cut of the pass, so the first token comes sooner. A greedy reply can be worded differently there, because the last bits of a long prompt's sums differ from before.
- On an H100 the products of a prompt's pass spend less time on turning a packed matrix's codes into weights, so the first token comes sooner; the scores keep every bit.
- On an H100 the products of a prompt's pass make a weight of 4, 5 or 6 bits in one step instead of three. Replies do not change.
- A server that gives its cache back to the GPU and finds no memory for it when it wants it again no longer runs one of its conversations slower from then on: the step recorded for the conversation in the first place is made again with the cache at the next try. The replies were the same.
- The tokens that a draft head or a draft model guesses for a sampled reply are now drawn too, from its own probabilities at the reply's temperature and cuts, and with the number that the reply's own draw of that token takes. Until now each guess was its likeliest token, which a draw at a higher temperature often is not. A seed gives the same reply as before, guessed ahead or not.
- Models with Mamba-2 layers (Nemotron), for several users at once and where a server guesses replies ahead: a token no longer moves its conversation's whole state in and out of GPU memory in each of these layers, but leaves a short note, and the state is written once in several tokens. The replies are the same. The notes take a few megabytes of GPU memory a user.
- With a seed, a sampled reply that is guessed ahead is the reply the same seed gives with no guess. Until now one that ran alone (guessed ahead by prompt lookup, a draft model or a draft head) used the seed's numbers differently: its tokens were as likely as ever, but not the ones the seed gives beside other requests or with `--no-draft`. Such a reply now has other tokens than before for the same seed. As many guesses are kept as before. What several requests at once can change in a reply's last bits, on a model with experts or in a step of many rows, they change as before; `--exact-replies` rules that out.
- A server's start says truly which replies are guessed ahead: every one, only those that run at once with others, only one that runs alone, or none and why. For models with recurrent layers it said "while one reply runs alone" whatever the server did: the line was printed before the memory for their guesses was made.
- One user's open tool call, JSON schema or penalty no longer holds up the replies of the others served beside it: the step puts what the request changes on that request's own row and chooses its token there, and the other rows' tokens, their guesses and the steps launched ahead go on as they would without it. The request itself has a token of every step too. Replies are the same as before. Log-probabilities and the samplers that read a whole row (DRY's, mirostat and others) are still made on the host, for every request of such a step.
- Beside a draft head a request with an open tool call, a JSON schema, a bias or a list of allowed tokens is guessed for as the others are. Its reply is the same as before.
- Beside a draft head or a draft model, a request with `tools`, with `bad_words`, or with a grammar that holds from the end of its thinking on has its tokens chosen on the GPU for as long as none of these is in force, as other requests have, and its guesses are made and kept the same way.
### Added

- AMD GPUs, as a preview: the releases for Linux x86_64 and Windows have kernels for them. They were tried on one small GPU inside a desktop Ryzen, and on no card yet.
  No ROCm is needed on the computer: `glyd run`, `glyd serve` and `glyd backend fetch` bring AMD's runtime from the
  release where a GPU of AMD's is here and the system has none. It is checked against the SHA-256 in the program, and no administrator rights are needed
  ([AMD's runtime](docs/backends.md#amds-runtime)).
- Kernels for the Radeon RX 6000 series (`rocm-rdna2`).
- `glyd doctor` says why an AMD GPU is not used, with the command that mends it. `install.sh` recognises an AMD GPU, and says that it is a preview.

### Changed

- The GPU of two compute units inside a desktop Ryzen is not used unless `GLYD_BACKEND` or `HIP_VISIBLE_DEVICES` names it: the processor is faster.
- Prompts of models whose attention reads the tokens that an indexer picks (Qwen): on an H100 the rows that still read every token before them take the attention that other models' prompts take there. A greedy reply can be worded differently on this card, because the last bits of its scores differ from before; `--exact-replies` computes them as before.
- Models whose attention reads the tokens that an indexer picks (Qwen), for 1 to 16 users on an H100: the products that make the attention's queries, keys and values and those of its indexer are one launch, at four, five and six bits. A greedy reply can be worded differently there, because the last bits of its scores differ from before; with `--exact-replies` nothing changes.
- Building the engine with `GLYD_ENGINE_ARCHS` naming `90` stops and says to write `90a`. Such a build succeeded until now, and on an H100 or an H200 a model at the lossless level ended in a launch failure, since the matrix products made for these GPUs are compiled only for `90a`. The released programs and the default build have `90a` and were never affected.
- The chat page of `glyd serve` and of the background service has a new look, that of Glyd Code's page: the same typefaces, colours and marks, light or dark as the computer is set. It opens on a box to type in, with the model's name in it as the catalog has it (`granite4.2:3b:wren`); a new chat is one button, and thinking, the speed and the computer's live figures are in one menu. Code in an answer is coloured, copied from its head or with the whole answer, and the page fits a phone.
- The chat page says that nothing typed leaves the computer only to a reader at that computer; opened from another one, it names the computer that has the model.
- The speed under an answer is shown where the menu says so; it is off at first.
- `GET /v1/models` of `glyd serve` has the catalog's name of the model as its `display_name`; its `id` is as it was.
- Packs of models whose router adds a learned value to each expert's score kept those values in 16 bits. Where the values are large and close together they became equal, and for some tokens other experts were chosen than the release chooses. They are kept in 32 bits now, as the release holds them. Every version up to 0.43.0 packed them so, at the levels kestrel, linnet, wren and hummingbird. Shown by a run on Nemotron 3.5 30B. By the values in the files, not run, the packs of Nemotron 3.5 Bolt 74B, Nemotron 3.5 Super-VL 120B, Nemotron 3 Super 120B, MiniMax M3.1, Beam, MiMo V2.6 and Inkling are hit too.
- A pack made before has to be made again, and a run says so when it loads one whose values have collapsed. A copy that an earlier version made in the cache is made again once at the next start, where the release's files are still on the computer. A pack you saved to a folder of your own you make again yourself.
- A machine of a `glyd cluster` that comes back under another address (after a restart of the router, or on another network card) is found and planned with there, with no new code and no question: it is known by the key it joined with. The same holds for the first machine: while one of its machines is missing it is announced on its private networks, and the others go to it where it is now, and to no machine that does not hold its key. Where the network stops multicast, or `up` runs with `--no-announce`, `glyd cluster join --at ADDRESS` tells a machine that has joined already where the first one is now. The cluster is still experimental.
- The key that `glyd cluster up` writes for the API no longer ends after an hour: `up` renews it as long as it runs, and it ends within an hour after. A key the operator took back stays so.
- `glyd cluster up` tells a busy machine from a lost one: a machine whose connection is open while it says nothing (it loads a model, its disk is slow), or that starts its part again for a new plan, is waited for 90 seconds before its layers move to the others, one that was stopped, whose program ended or that the network does not reach 30 seconds. Where the network reaches no more than half of the machines, which with two machines is so as soon as the other one is not reached, nothing is moved for three minutes. A first machine that slept holds that time against no other. `up` says why a machine was lost, and `glyd cluster nodes` has it in a new field, `presence`. A machine that is started again after a power cut takes its place at once instead of waiting for its old connection to time out, and one that works out a new plan goes on answering meanwhile. The cluster is still experimental.
- `glyd cluster join` needs no code and no model name any more: it finds the first machine on the local network, both screens show the same four check words, and a yes on both lets it in. It uses its own copy of the model where it has the same files, else it asks to take them from the first machine. `--cluster NAME` picks one of several, `--at ADDRESS` asks one that is not found, and a cluster of another release or name is told apart in words. The first machine is announced (the cluster's name, its release and its address) only while it waits for others, on the private networks it is on; `glyd cluster up --no-announce` announces nothing. The codes carried by hand work as before. `glyd cluster status` and `ls` say whether machines can still ask, and `glyd cluster join` alone starts a machine's saved part again. The cluster is still experimental. `glyd cluster up` also works on a network of IPv6 alone. It asks for the others sooner after the yes, and Ctrl-C ends it at once while it waits for them.
- `glyd cluster` answers more than 32 requests a second from the programs of one computer. Short requests that followed one another quickly were refused with "Too many connections at once".
- `glyd cluster` takes more than eight new connections a second from one computer: short requests that follow one another quickly, and many requests that begin together, no longer fail with "one of the machines that run the model stopped answering". A machine the cluster knows waits for a place where all are taken; any other address holds four at most.
- `glyd cluster` answers several requests at once: as many as fit beside the model's layers, up to 8, or `--sessions 1` to `16` (it was one, or two). The requests share each machine's passes, a new prompt is read in chunks between them, and every request gets the answer it gets by itself. `up` prints how many it holds and refuses a number that does not fit with the one that does. With more than two sessions the machines' data ports are new (9841 and up): `up` and `join` print the ports a firewall has to let through.
- `glyd cluster`: a client that leaves gives its place back as soon as the step it was in has ended, not five seconds later. An answer that takes longer than 60 seconds goes on in the same stream instead of failing.
- `glyd-engine rangeworker` takes `--sessions` up to 16 and a new request `run_step`: the next token of several sessions in one pass, each row with the bits of its own pass.
- `glyd cluster`: a busy cluster could close a machine's connection by mistake when two checks met at the turn of a second, and the answers over it ended.
- `glyd cluster`: a machine that has loaded its layers is heard before the next one has started its part, for any number
  of sessions, and where a machine cannot reach the next one, `up` names both and the port.
- `glyd cluster`: a conversation's next turn reads only its new tokens. The machines keep each session's last conversation, for the requests of the same token and the same `cache_salt` (a new field, as `glyd serve` reads it) alone, until another takes its place or the token is withdrawn or runs out. The usage says how many tokens were found (`prompt_tokens_details.cached_tokens`) where the request has a `cache_salt`. Where one machine runs the whole model behind a server of its own, a request without a `cache_salt` gets the OpenAI API's fields of the answer; one with it gets all that the server writes. A prompt that takes longer than 60 seconds to read goes on instead of failing.
- `glyd-engine rangeworker`: `begin_session` takes `from`, an open session that goes on after its first tokens in place of a new one.
- `glyd cluster`: a token of a streamed answer goes out as soon as it is there. It could wait up to 40 ms until the client had acknowledged the one before, on a connection that carries data both ways, and on systems that always put that off.
- On some Linux systems `glyd cluster` could not save its files: `init`, `prepare` and `up` ended with "SECURITY_Storage: operation refused" or "AtomicCommit". Seen on Linux 6.8 for an ordinary user, and for root in a container whose state lies on a mounted volume or in memory. Its files are now saved there too, readable by their owner alone as before. Where an earlier try left a half-made folder behind, `init` and `prepare` name it: remove it and start again.
- `glyd cluster` finds the GPU kernels that the installer fetched. A default installation of 0.42.0 or 0.43.0 keeps them in your cache folder, and a cluster's stage looked for them elsewhere, so it did not load the model. `up` and `join` now fetch kernels that are not here yet before anything starts, with your proxy, certificates or mirror, and nothing is fetched where you are offline (`HF_HUB_OFFLINE=1`). The Docker image has its kernels inside and was not affected.
- On a computer with GPUs of different kinds, a cluster's stage runs on the GPU it was planned for: the plan counts them as `nvidia-smi` does, and the engine counted the fastest first.
- `glyd cluster up` and `join` find a model that is in the folder `XDG_CACHE_HOME` or `HUGGINGFACE_HUB_CACHE` names, as `glyd run` does.
- Where a cluster's stage ends before it has loaded (no CUDA driver found, a crash), `glyd cluster up` says the last lines the engine wrote, and they are in that stage's `daemon.log`. Until now they were thrown away and the screen said "did not load (Transport)".
- `glyd cluster status` (an experiment, as the cluster is) shows the cluster on any of its machines: the model and whether it runs, the layers each machine holds, its memory and GPUs, what was measured between the machines, downloads, and what needs a hand (another release of Glyd, a machine on Wi-Fi alone, memory on the disk). `--json` and `GET /v1/cluster` give the record itself. The cluster's page shows the same, now on every machine and not the first alone, at a phone's width and in the dark.
- Every machine of a `glyd cluster` (an experiment) answers the API that `glyd serve` answers, at its own 127.0.0.1:9750: OpenAI's chat completions, completions and Responses, Anthropic's Messages, and Ollama's. Until now it was chat completions alone. `up` prints the address, the model's name and a file with the key. A reply longer than one run of the cluster goes on by itself, and so does one whose machine was lost, with no token twice or missing. What a cluster does not do yet (JSON schemas, forced tool calls, images, log-probabilities, penalties, embeddings) is refused by name; the guide lists it.
- `glyd code` on a Mac, and on a computer without a graphics card, starts its model with the context that a coding agent needs, 32,768 tokens or more where the memory holds them. It started it with 8,192, and the first task could end in an error.
- Long prompts are read faster on GeForce RTX 40 cards, the L4 and the L40S by models with short convolutions, LFM3 and Nemotron-H among them: a convolution runs over a pass's rows side by side instead of one after another. Replies do not change.
- With the host tier of KV pages (`--kv-host-memory`), one poor reading of the rate copies back go at no longer turns the tier off for as long as the server runs. A server that started while another program held the GPU or its bus priced every copy back out and never measured one again. A reading far under what the bus carries is now asked again before it is used, and where copies are declined the rate is measured again from time to time. The start and the log say the rate and the number of copies declined, and `kv_host` of `/v1/glyd/info` has them where cached usage is shown.
- `/stats` says how many blocks the host tier gave back, how many copies it declined and the rates of its copies only where the server tells its requests their cached tokens (`GLYD_ENGINE_CACHED_USAGE=1`); they are null elsewhere, as `prefix_hit_tokens` is. `/metrics` has them as before.
- Faster: a prompt's step, on the models that keep a table in the computer's memory (Qwen 4's n-gram table), and any step beside which conversations' key-value blocks are copied to the
  computer's memory on the models that wait for a step before they prepare the next (such a table, adapters, exact replies). The copies were put before that wait, so the GPU stood idle after them
  until the next step was prepared; they now go behind it. And a prompt's thousands of rows held in memory are copied by several threads, where one copied them all.
- A development build set `GLYD_PROF=1` prints the kernels launched beside the times: a pass's, each operation's, and those of one layer of each kind the model has, with how many ran as the nodes of a replayed graph. `GET /v1/glyd/prof` and `bench --out` carry them (`launches`, `layers`).
- On an H100 the prompts of models whose linear attention has a decay for each key channel (GLM Flash, Kimi, Ling) are read in two passes a layer: what does not depend on the conversation's state is made for all of a prompt's parts at once, and only the rest runs in order. A greedy reply can be worded differently there, because the last bits of its scores differ from before; `--exact-replies` computes them as before.
- Part of #138. Faster on GeForce RTX 40, L4 and L40S GPUs: prompts of the families with linear attention by the gated delta rule (Qwen 3.5, 3.6, 3.8 and 4). The part of the rule that does not depend on the state is
  computed for all of a pass's tokens at once, and the rest on the GPU's tensor cores.
- Part of #138. A model file whose linear attention has value heads that do not share its key heads evenly is refused by name before anything runs.
- A server of a Qwen3.5, Qwen3.6, Qwen3.8 or Nemotron 3 model guesses ahead with the release's own draft head, for all its users at once. The head never refuses a model that ran before, and a context given with `--context` is held first: the head is then loaded only where there is room beside it. Where no context is given, the head takes its memory before the context grows to fill the GPU, so on a GPU the model just fits the default context of such a server is shorter than before, though never under 8,192 tokens a user for the head's sake. The plan says which of the two happened, what the context would be without the head, and how to get the other. At penguin, the release's own weights, a server does not load the head yet, and says that too. Every token is still the model's own choice. How many guesses a reply gets, up to three, follows from how many were kept and from the measured time of the steps, and where the guesses do not pay for themselves the server goes back to plain steps. A conversation saved with `glyd kv save` is restored only by a server that has the head as the one that saved it had, or has none as it had none. `--no-draft` leaves the head out, and so does `--exact-replies`, which `glyd fit` takes now too, so that it can plan such a server.
- A server started for one user (`--users 1`) uses the draft head that comes with a Qwen3.5, Qwen3.6, Qwen3.8 or Nemotron 3 model, as one for several users does.
- A server that guesses ahead with a release's own draft head leaves the head only when the last rounds agree that it does not gain, not after a few rounds of bad luck, and tries it again sooner. It counts its own work between two steps when it chooses how many guesses to make, and a change of the GPU's clock no longer keeps a head that is of no use. It leaves the head for as many users as it is of no use to, and for more, and keeps it for fewer: a request that runs alone after a busy phase has it at once. On a model with experts a step has a row for every guess the plan keeps a place for, with 16 users too, where it had none. Such a step can be more than 16 rows from 5 users on, where without a head that begins at 17: past 16 rows a reply may part from the one with no guesses where two tokens are nearly as likely. `--exact-replies` leaves the head out and holds every reply to the one the request gets alone.
- A server that guesses ahead with a release's own draft head runs fewer steps without a guess to learn what the guesses are worth: a trial is shorter, a step that had no guess anyway counts as part of one, and no new trial is made while the guesses gain clearly more than the time of a plain step varies by.
- A packed copy of a Qwen3.5, Qwen3.6, Qwen3.8 or Nemotron 3 model keeps the release's draft head (its `mtp.*` tensors), packed at the copy's level. The model's own weights are the same bytes as before, a copy made earlier loads as it did.
- A server of a Gemma 4 model whose draft model is there guesses ahead for up to 16 users at once, where until now it did so for one user alone. The draft model has no keys and values of its own: it reads the model's, so a prompt costs it nothing and a conversation has no more to keep for it. Every token is still the model's own choice, and how many guesses a reply gets follows from how many were kept and from the measured time of the steps.
- The draft model takes its memory from the conversations: on a GPU that the model and its conversations fill, a server of several users that was given no `--context` has a shorter context for each user than before, though never under 8,192 tokens for the draft model's sake. The start's `Plan:` line says how long the context would be without it, and `--no-draft` gives it back. A context given with `--context` is held first, and the draft model is loaded only where there is room beside it. One user is served as before, and `--exact-replies` and the 12-bit keys and values leave the draft model out.
- A release's folder that has a draft model in its `draft/` now drafts with it at every level. Until now a level that is packed on this computer first ran without it and did not say so. Where the plan has room for a draft model and none is found, the start says so.
- `/stats` counts what a draft model guesses for a server of one user too (`drafts`: the rounds, the tokens guessed and the tokens kept). Until now they stayed at zero there, though the draft model worked. The same holds for a draft head whose guesses are checked in rounds of their own, as they are where a model runs across several GPUs.
- A Gemma 4 draft model that was made for another model is told apart before anything is loaded, by its width, its vocabulary and its attention heads. With `--draft` the start ends there and says what does not fit; one in the model folder's `draft/` is left out, the model is served without it, and the start says so. Until now one of another width ended the start with an error about the shape of a matrix. One with a single query head, or with another vocabulary, loaded, and then every request failed with an error.
- Replies that repeat their prompt are guessed ahead for several users at once, not only when one reply runs alone: a file written out again with one change comes much faster with 4 and 8 users, and faster with one. A reply in the model's own words is as fast as before or a little faster: guesses run only where they are likely enough to pay for their place in the step.
- `/stats` has `drafts` and `/metrics` has `glyd_draft_rounds_total`, `glyd_draft_tokens_total` and `glyd_draft_tokens_kept_total`: the rounds of guesses, the tokens guessed and those the model kept.
- Replies that repeat their prompt are guessed ahead for several users at once in the families with recurrent layers too: Gated DeltaNet, Mamba-2, Kimi delta attention and short convolutions. Until now only the families whose layers all attend had it. The guesses keep the states after each guessed token in up to an eighth of the memory planned for the conversations.
- Part of #138. Replies with a temperature are served faster with several users: the step picks their tokens on the GPU, all at once, where the host picked them one after another and the GPU waited. Temperature, top-k, top-p and min-p are done this way, and a seed gives the same reply as before. Requests with a penalty, a grammar, a bias, log-probabilities or another sampler still have their tokens chosen on the host.
- Qwen models with an n-gram embedding have their token embedding on the GPU, and no longer in the computer's memory, where the context, the users and the guesses leave room for it; `glyd fit` shows the bytes it takes. It is held without loss at every level, so the replies are the same.
- A prompt's tokens are read from the packed embedding in one launch, where every block of 64 vocabulary rows they touch was unpacked in a launch of its own. The engine no longer keeps GPU memory for the unpacked blocks. Replies are the same.
- Embeddings of inputs longer than the window plus one pass were computed without part of the input. This took a model whose layers have a sliding window and read their tokens in order, on a server with a larger context than the default. The cache is now given room before each pass.
- A release in the layout of Llama, Mistral, Qwen2 or Qwen3 whose own code reads its input both ways or ranks in a way of its own, by the name of its class, is refused by that name instead of being run as the plain model.
- On an H100 a server with 9 to 64 requests at once has room for all three guesses of a release's draft head for each of them in every step, and makes fewer only where that writes clearly more tokens. Gemma's draft model guesses there for up to 64 requests at once instead of 16.
- `--exact-replies` is refused on the CPU, where nothing held it yet. Up to v0.43.0 a server started there with the flag, the variable or the config file's key, said `Exact replies:` and answered `"exact_replies": true` in `/v1/glyd/info`. Leave the setting out there.
- The packed copy that Glyd keeps of a model's experts, for a model it saves no whole level of (Qwen4), now says which way its codes were chosen (`"fit"` in the copy's `glyd.json`). At kestrel and wren, where that way has changed, a copy made by an earlier Glyd is made again at the next start, once, and the start says so. Until now it was read as it was, beside matrices packed the new way. The new copy is written beside the old one and takes its place when it is whole. Where it can not be made (the disk is full, or the folder can not be written), the old copy is read and the start says why. Packs you made or downloaded yourself are not made again.
- Faster: steps of 17 tokens and more, and prompts of up to a few hundred tokens, of models with experts. An expert's tokens are taken 16 at a time while the experts have few tokens each, which leaves
  room for two blocks of work at once on each of the GPU's processors where groups of 32 or 64 took a processor each. Measured on an L40S and an H100, with and without a gate, in the layouts of four
  to six bits. Replies are the same to the last digit.
- Mixture-of-experts models at the wren level read a prompt and write replies faster on GeForce Ada GPUs, the L4 and the L40S: a layer's experts, both matrices and their sum, are now one piece of work on the GPU in place of three, with no gap
  between them. Every value the experts compute is the same to the bit.
- On an H100 the experts of a prompt's pass of 256 tokens or more are computed by kernels made for that card, whether the model is packed or in the FP4 or FP8 of its release; where the experts are held in the lossless 12-bit layout, those of 512 tokens or more. A greedy reply can be worded differently there, because the last bits of its scores differ from before; with `--exact-replies` nothing changes.
- A Nemotron-H reply no longer changes in its last bits with the number of requests beside it, up to 16 at once: each expert's sum is always added in one order. Before, the order followed how many requests shared the step, and at a near tie another
  token could be picked. A prompt's bits, and those of a step of many requests, are the ones they were.
- With `--exact-replies` or `GLYD_ENGINE_BATCH_PREFILL=0`, a mixture-of-experts model whose experts are all in one GPU's memory writes up to 16 replies in one step in place of one a step, each still the reply the request gets alone. The hummingbird
  level, experts in the expert cache, experts across GPUs, and Kimi-K3 and ERNIE 5.5 (their experts work in a latent space) stay at one a step.
- The README shows the logo of who makes each supported model family.
- Decoding with 1 to 16 users at once is faster on Ada GPUs for every model family, not Gemma 4 alone: whether a product of a few rows is the engine's own or the GPU library's now goes by the matrix's shape, its level and the GPU's
  processors. Where a product changed hands its last digits differ from the version before, so a reply may too; a row's result still does not depend on the rows computed beside it. Other GPUs, and Ada GPUs of fewer than 58 processors,
  decode as before.
- Steps of 17 to 64 rows that all decode (more than 16 users, or fewer with their guessed tokens) take less time on Ada GPUs of 58 processors and more: the matrices that suit the engine's own few-row products are multiplied there
  by one kernel that all of the GPU's processors share, written after vLLM's Marlin (NOTICE). A step of up to 16 rows gives each row the bits of its own, as before; on models with no experts whose matrices nearly all suit
  these products, a step of 17 to 64 rows gives each one other set of bits, the same at any of those counts. `--exact-replies` keeps one set for every step. Replies that repeat their prompt are guessed ahead at 16 users too,
  with up to 48 rows a step. A step that also reads a prompt computes as before, and so do other GPUs.
- The memory of a server's steps is sized by what one kind of layer needs, where it was sized by the most of every kind at once: Gemma 4 12B with 4 users of 131,072 tokens holds 420 MiB for its steps, where it held 733. It
  grows with the users, the tokens guessed for them and the context, and the plan now counts it so. The recorded plans that change are those that held too little: a model of 2.4 trillion parameters with four users (its
  smallest need rises by 0.6 GiB; over eight GPUs, two fewer experts a layer stay in GPU memory), and a dense model of 130 GB in bf16 on a card of 16 or 24 GB, which leaves one more layer in the computer's memory.
- Decoding with 9 to 16 users at once is faster on Ada GPUs: a product of a few rows by a matrix with fewer 64-row blocks than the GPU has processors now asks for its next words ahead of time, or splits each block in two. With 8 users or
  fewer it is as fast as before, and the replies are the same to the bit.
- Replies for 1 to 16 users on an H100, by every model packed at four, five or six bits: the products by the larger matrices of a step, and the scores of its tokens, have a kernel with a form of its own for up to 8 tokens; a token's scores are the same to the last bit in both forms. A draft model's have it as well. A greedy reply can be worded differently there, because the last bits of its scores differ from before; with `--exact-replies` nothing changes.
- Replies for 1 to 16 users on an H100, by every model packed at four, five or six bits: the products by the smaller matrices of a step have a kernel of their own. Where there is room for it, a copy of those matrices in 16 bits is kept beside the packed ones, and `glyd fit` counts it. A greedy reply can be worded differently there, because the last bits of its scores differ from before; with `--exact-replies` nothing changes.
- Replies for 1 to 16 users on an H100, by every model packed at four, five or six bits: all of the GPU's processors share the products by the larger matrices of a step. A greedy reply can be worded differently there, because the last bits of its scores differ from before; with `--exact-replies` nothing changes.
- A first install is easier to read. `install.sh` and `install.ps1` end on a short summary (`glyd doctor --short`: the GPU, the free memory and disk, and in full only what there is to fix) and the command to type next, with the line that puts `glyd` on the PATH right before it; and `glyd` with no arguments shows the ten commands to start with (`glyd help --all` lists every command and option).
- `glyd fit MODEL --cluster 16,16,24` on a Mac plans for the machines that are named. It planned for the Mac's own GPU where that runs the model.
- `glyd fit` prints a Windows path with a short folder name (`C:\Users\RUNNER~1\...`) in its commands as it is. It stood in single quotes, which the Windows command prompt takes as part of the name.
- `glyd fit --users N` on a Mac's GPU, and on a computer without one, counts the keys and values of all N users, as `glyd serve` does. It counted one user's and could say that a level fits where the server refuses it. Where a model does not fit, the advice names fewer users, and less context only where more than 2,048 tokens were asked for.
- A server whose host tier is full (`--kv-host-memory`) finds more of the conversations that come back to it. A KV block that the tier let go for room was copied to the computer's memory again at once where its conversation had come back before, and took the place of a block that was still wanted. It is now copied again only once a request has asked for it since, or once as the GPU gives it up. With ten conversations by turns and a tier too small for all of them, the third turn finds about 22,100 of its 22,570 prompt tokens, where it found about 15,900. A model with a sliding window had this already.
- Replies of Gemma 4 may be worded differently from the last release's: its attention scores stay in 32 bits, as the release's own class computes them by itself, where they were rounded to 16 before. Measured on the same texts, the distance to the release's own model in 32 bits is no larger than before.
- `glyd code` needs no model's name. It opens on the model it worked on last; the first time it lists the ones on this computer that call tools and fit it, and asks which. Where there is none, it finds a recent model that fits this computer and says its name, its licence, the size of its download and about how long that takes, and downloads it after a yes. `glyd code -- --continue` goes on with this folder's last conversation, with no name either.
- A second `glyd code` works on the model that the first one loaded, where each window loaded a model of its own. The model stays until the last window is closed.
- `glyd fit --json` says the model's parameters (`parameters`).
- For `glyd code` a model is a path only where it is written as one, as in `./NAME`.
- Glyd Code, our own build of the coding agent OpenCode (MIT; not made by or affiliated with the OpenCode team), comes with Glyd's releases, and `glyd code` opens it. The first time it says how large the download is and asks once; the program is then fetched from the release that belongs to your Glyd and checked as `glyd update` checks a release (`glyd update --glyd-code` does it with no question, `glyd code --remove` takes it away). A panel beside the conversation shows the model, its level, the memory it holds and the context in use; every model of this computer that calls tools is in the list, and choosing one loads it. By itself it calls no other computer: no update check, no reports of use, no hosted models, no sharing; providers and tool servers that you add keep working, and are the only ones in its lists. Its settings, conversations and logs are in folders of its own, so an OpenCode you have installed is not touched. Where you say no, or nobody is there to ask, an installed OpenCode is opened as before. OpenCode's part that drives Claude Code is not in it, for its licence.
- `glyd code --web` opens Glyd Code on a page in the browser: the same agent, folder, model and conversations as in the terminal, with the model, its level and the memory it holds under the first screen's box, and with its context too in the panel beside a conversation. The page is on this computer alone, behind a password made for that start, and the link that opens it signs you in once, so there is nothing to log in to. The browser is told to refuse every address but the page's own. It is the page of OpenCode (MIT; not made by or affiliated with the OpenCode team) with changes of ours, all in `code/`.
- Where a model keeps part of its weights in the computer's memory, Glyd Code says how much beside what the graphics card holds, and so does `/v1/glyd/info` (`load.host_weights_bytes`). The line under an answer gives its tokens per second once you turn that on in the settings.
- The model that `glyd code` offers where none is here is the largest recent one of the catalog that runs well on this computer and is downloaded within an hour at 100 Mbit/s. A larger one that takes longer is named beside it.
- `glyd code` loads a model with part of its experts in the computer's memory without a question where the plan keeps a working pace, and says the speed that is planned. It gives a model the 32,768 tokens of context that an agent needs where there is room for them.
- The list of models in Glyd Code ends with those that this computer runs and that are not here yet, each with the size of its download. One that you choose is downloaded after a yes, with how far it is on the screen, and then loaded; a download that you stop goes on from there the next time.
- Where another model of yours holds the memory that a model for `glyd code` needs, it says which one, how much it holds and what lets go of it, and offers to work on that one.
- The panel in Glyd Code says when the model's engine has stopped, and that the next message loads it again.
- `GET /v1/models` of the background service lists a model that is loaded at a level packed on this computer by its name with the level, as in `qwen3.8:27b:linnet`.
- `/variants` in `glyd code` lists what the model's own chat template can do of its thinking: `none` and `thinking` where it has a switch, `low`, `medium` and `high` where it takes how much, and nothing where there is nothing to choose. A model that thinks before it edits takes longer to answer. A session begins as the template has it.
- `GET /v1/glyd/info` says in `chat_template.enable_thinking` what the model's chat template does where a request does not say: `on`, `off`, or `model` where it leaves it to the model; null where it has no such switch.
- `glyd code [MODEL]` with an OpenCode of your own (where you said no to Glyd Code, or nobody is there to ask) opens it in this folder (`--dir FOLDER` for another), already working on a model that runs on this computer. OpenCode is a project of its own (https://opencode.ai) and is installed from there; where it is not here, the command prints its install line and ends. A `glyd serve` or the background service that runs already is used; else the model you name is loaded with the context an agent needs, and let go when OpenCode ends. An agent runs the commands its model asks for, so each request goes to a server that has proved, for that request, that your own account started it. OpenCode ends with `glyd code`, however that ends. The first line says which model answers, at which level and with how much context. `-- WORDS` go to OpenCode (`-- --auto`, `-- run "TASK"`), but for those that would replace the model, the server or the folder; when it ends, the command that goes on with the conversation on the same model is printed. No file of OpenCode's is changed, your other providers stay in its list, and a server's key is in none of its settings. `--web` opens OpenCode's page in the browser instead, on this computer alone and behind a password made for that start. `glyd connect opencode` prints the settings for those who want them in a file of their own.
- A server that guesses replies ahead with a release's own draft head has room for up to three guesses for each of more users in one step, where the states that a guess needs are small. Where they are large, their copies take at most an eighth of the GPU memory that is there for conversations, beside one copy for each user. The server's start says how many guesses there is room for.
- Fixed: a model with a sliding window (Gemma 4) could end a reply early with "the cache holds fewer with nothing else running", where the reply ran in an engine with
  room for one user (`glyd run`, or `glyd serve --users 1`) and was drafted by prompt lookup, and could answer an edited or shortened conversation from keys and
  values that were no longer that conversation's. Guessed tokens that are not kept no longer cost a sequence a block of its window. Both are in v0.43.0 too; there
  `--no-draft` avoids it.
- Servers that guess replies ahead for several users at once run their steps faster in the families with linear attention by the gated delta rule (Qwen 3.5, 3.6 and 3.8), with the release's own draft head and with guesses looked up in the text. A step no longer moves a conversation's whole state in and out of GPU memory for its own token and again for each guess: every token leaves a short note, and the state is written once in several tokens. A guess that is not kept is written over. The room for guesses takes less memory than before, so on a GPU the model just fits a conversation may be longer. Every step computes the same bits as before.
- A model with a draft head or a draft model makes the later guesses of a step only for the sequences whose guesses are in use. Where a server drafted for a few of many sequences, the GPU made guesses for all of them. No reply changes.
- On an H100 a server that guesses ahead with a release's own draft head, or with Gemma's draft model, no longer waits between the passes that make the guesses, and sends a step's tokens while the next guesses are still being made. The replies and the guesses are the same as before.
- Where a model with an indexer (Qwen) guesses with its own draft head, the head chooses the tokens it attends to once a step: its second and third guess read the choice made for the first. A guess is still checked by the model, so replies stay what they were; how many guesses are kept may change a little in long contexts.
- The host tier of KV pages no longer slows the replies that run. The blocks the GPU's cache will let go next are copied to the computer's memory ahead of
  time, beside the steps, in transfers of many blocks, 12-bit pages too; a block that is needed before its copy was made waits for it only where its
  conversation came back before, and is let go otherwise. A conversation on a model with recurrent states is found again however many ran since. Two new
  counters, `glyd_kv_host_stored_bytes_total` and `glyd_kv_host_blocks_unread_total`, show what the copies cost and how much of it no prompt used.
- The host tier of KV pages (`--kv-host-memory`) holds more conversations of a model with sliding-window layers (Gemma 4) in the same memory, and copies less to fill it. Of those layers a conversation goes on from the last window alone, and they are most of such a model's cache; the tier held them for every token. A request that parts from an earlier one in the middle of its text, such as the second one to begin with a system prompt that others share, reads that start again once; the window there is then kept on the GPU.
- On such a model the host tier, once full, lets the conversation go that was asked for longest ago, and keeps what it holds while all that come were away for longer. More of a conversation that is asked again is found there.
- Faster: prompts, and steps of several users, on the models whose sparse attention picks what each token reads by an indexer (Qwen 4, GLM-5.3-Flash, DeepSeek-V4), most of all where the server's
  context is long. The indexer's scores were laid out for every block of tokens the context could hold, however short the text was; they now take the text's own, a prompt's tokens read
  the blocks' keys together, and the best blocks are found in fewer passes over the scores. No reply changes. On Qwen 4 their room takes less of the GPU's memory too, which goes to conversations.
- Decoding is faster where a step has several rows of one conversation, as with guesses from a model's own draft head, from a draft model or from the prompt: the conversation's keys and values are read once for all of its rows. Models
  that keep them in 16 bits also decode faster for many users without guesses. Replies are the same to the last digit.
- The GPU library's `glyd_gpu_kv_decode_bf16` asks that the cache begin on a 16-byte line, as `glyd_gpu_kv_prefill_bf16` does (C API 27; a 4-byte line before). The engine refuses another start in words.
- On models with sliding-window layers, a long prompt no longer pushes the conversations kept beside it off the GPU before it uses its own blocks again. Such a model goes on from a kept conversation only while its sliding-window layers still have the last stretch of it, and a long prompt took those stretches while the blocks it had itself moved past waited unused. With the computer's memory keeping what leaves the GPU (`--kv-host-memory`, on by default) they had to be copied back; without it, those conversations' next turns ran again from their first token: of eight conversations kept by a server of four users, three were found after a long prompt, and all eight are now. What a next turn is likely to go on from is kept too: the end of each prompt, the end of a start that requests share, and the end of a start that was lost once and run again. The sliding-window layers' part of the cache still bounds what is kept, and grows with `--users`.
- `/stats` counts the requests that found less of their start in the cache because a sliding-window layer no longer had it (`prefix_window_lost`) and the prompt tokens run again for it (`prefix_window_lost_tokens`); `/metrics` has them as `glyd_prefix_cache_window_lost_total` and `glyd_prefix_cache_window_lost_tokens_total`. Like the count of tokens found, they are told only where the server's callers are one user (`GLYD_ENGINE_CACHED_USAGE=1`).
- On an H100 a step of up to 16 tokens reads a conversation's keys in up to 32 parts beside one another, where it read them in 16. A greedy reply can be worded differently there, because the last bits of its scores differ from before; with `--exact-replies` nothing changes.
- On an H100 the sliding layers of Gemma models and the attention of Granite, Dory and Cosmos models read a conversation's keys once for its next token and the guesses after it, in steps of 17 or of 32 tokens and more, by the layer. A greedy reply can be worded differently there, because the last bits of its scores differ from before; with `--exact-replies` nothing changes.
- `glyd fit` on a computer whose GPU has too little memory free to start on, because another program holds it, says that the GPU was found and how much of its memory is free, and names the fix; `glyd run` says the same. `fit` planned for the CPU backend and said that no GPU was found.
- A model that a group of GPUs refuses while it loads ends with the refusal alone: every GPU's thread has ended before the error is returned.
- After `glyd update`, a terminal says that the icon that is shown is the old one until it is quit and shown again; the icon's own words say so only where another version was installed. An icon set to be shown at login after an update starts at the next login on Linux (its entry named a file that was gone), and `glyd update OLD` on Windows puts the icon's program back too.
- A GGUF file of Mistral Large 4 is read with the epsilon it names for its indexer's layer norms (`attention.layer_norm_epsilon`), on the GPU and on the CPU. It was taken for 1e-6 whatever the file said.
- Offline, a model whose folder is in the cache with a file missing is refused by the name of that file and with the command that fetches it (`glyd pull MODEL`). The message spoke of the Hub before.
- A packed matrix whose width is a multiple of 16 but not of 64 multiplies a prompt's chunk of any length. More than 64 tokens at a time were refused with "own kernels do not take this call", which a model with such a matrix met in its first long prompt.
- A completions or chat request with `prompt_logprobs` no longer has the server's log say that it is a field the server does not know and that it has no effect: it was read and answered all along. A test now holds the list behind that line to the fields the server reads.
- `glyd pull` downloads a model that only the CPU backend runs, and says so with the command that runs it (`glyd run MODEL --device cpu`). It refused such a model.
- A Mac's GPU runs latent attention, attention and a feed-forward side by side, the other linear attention (Kimi delta), attention whose values are its keys or read the embedding, queries scaled by their position, LayerNorms, experts chosen by groups, a shared expert averaged with the others, MLPs with limits, and residuals of two factors. Models that need them ran on the processor before.
- A model saved at penguin runs on a Mac's GPU: it ran on the processor.
- On an H100 models with latent attention (Kimi, GLM, Mistral, Hunyuan, ERNIE, Ling, LongCat, A.X, dots) and with DeepSeek's compressed attention read each token's latent once for 32 heads, in prompts and in reply steps, where every head read it again. A greedy reply can be worded differently there, because the last bits of its scores differ from before; `--exact-replies` computes them as before.
- `glyd run`, `glyd serve` and `glyd fit` say in words what a level holds at other bits than its own: Nemotron models at wren keep their routed experts and feed-forwards in four bits and everything else in six bits, as they did, and now the line of the load and a note of `fit` (`parts` in its JSON) say so.
- `--exact-replies` holds on a Mac's GPU: a request's reply has the same tokens and log-probabilities alone, beside other requests, when it is asked again and as a conversation goes on. The server checks it on the Mac it runs on as the model loads, and refuses in words where a bit differs. Up to v0.43.0 the flag was taken there and nothing held it. Prompts are read slower with it.
- Mixtures of experts on a Mac's GPU: at penguin, kestrel, linnet and wren the experts' products take the same kernels as a dense model's, and those of several tokens that chose one expert are computed together. Until now they took the plain ones. The experts of an MLX checkpoint still do, and long prompts are still slow for such models.
- A Mac's GPU runs kestrel, linnet and wren, not penguin alone: `glyd run MODEL:kestrel`, `glyd serve` and `glyd fit` take the dense models and the
  plain mixtures of experts of the Metal backend at every one of the four levels, from the model's packs as they are, with several users in one pass
  and conversations kept between turns. Before, a lossy level went to the CPU backend, which holds the weights decoded: Granite 4.2 3B at kestrel now
  takes 2.8 GiB where it took 6.8. `glyd fit` names the Mac's GPU as the place of each level it runs there.
- A mixture of experts whose release keeps a layer's experts as a tensor each, or stacked in one, runs on a Mac's GPU from the release's own weights
  at penguin.
- The Mac's GPU backend is made faster: the products of the four levels and attention have kernels of their own for a token and for a prompt, the next
  step is launched before the one before it is read back (#1275), and a server reads a new prompt in the same pass as the replies being written.
- On a Mac, `glyd run` and `glyd code` with no name offer a model by what it reads for a token against the memory bandwidth of the Mac's chip, not the largest that fits: at a lower level where that helps, and the smallest one, as one that the Mac can run, where every one would be slow. A family named with no size (`glyd run granite4.2`) takes its size by the same rule, and on a computer with no graphics card the smallest. A size or a level that you name is taken as it is, and a line says where the Mac is slow with it.
- On a Mac the service is no longer held back as housekeeping by launchd: a model it serves writes as fast as one started in a terminal. A service that is already installed gets this with `glyd service install` once more.
- On an H100 the attention of a step of 65 to 128 tokens, as where replies are drafted for many users at once, reads a conversation's keys once for all of its rows, in the tiles that a step of 17 to 64 tokens already takes. A row's sums are the same in every step of 17 to 128 rows. A greedy reply can be worded differently there, because the last bits of its scores differ from before; with `--exact-replies` nothing changes.
- Models whose layers choose among experts, for many users at once on an H100: a step of up to 255 tokens runs a layer's experts in one launch, with a gate or without one, at four, five and six bits. A reply may be worded differently from one made in a step of another size; `--exact-replies` keeps the sums as they were.
- On an H100 the attention of models whose rows read only the parts of a conversation that an indexer keeps (MiniMax) walks those parts alone, where it walked every token and left most of them out; and the attention with a bias by distance (Inkling), with values narrower than its heads (MiMo) or over latents of 1,024 channels (dots) runs on the GPU's tensor cores as the other families' does. A greedy reply can be worded differently there, because the last bits of its scores differ from before; `--exact-replies` computes them as before.
- An H100 has what GeForce RTX 40 cards, the L4 and the L40S alone had: a layer's gated experts run in one launch for up to 16 tokens at a time, and a long prompt's short convolutions run side by side over its tokens. The gated delta rule of Qwen models reads a prompt in two passes there, by which a greedy reply can be worded differently, but not with `--exact-replies`.
- Image and clip URLs in a request: an IPv6 address that stands for an address of this computer or its network (NAT64, 6to4, Teredo and others) is refused as that address itself is, and of IPv6 only global unicast addresses are fetched from.
- On a Mac's GPU a reply to one to four users takes a little less time a word: a weight's code is made a number by its bits, where it was converted. No reply changes for it. Timed on an M2 only.
- On a Mac's GPU a conversation's keys and values are kept in 16 bits, as on an NVIDIA GPU: half the memory for the same context and users, so longer contexts or more users fit, and `glyd fit` counts them so. Long conversations of models in which several query heads share a key head take less time a word. The words of a reply can differ from those of the version before. Timed on an M2 only; a GPU on which the new kernels do not build keeps the ones of before.
- On a Mac's GPU a step spends less time in its layers' norms: the parts of a row are read at once, not one after another. The words of a reply can differ from those of the version before. Timed on an M2 only.
- On a Mac's GPU a step that writes for several users takes less time: up to 48 rows go by kernels that decode a weight once for eight or sixteen of them, in groups that do not wait for one another. All of these kernels add in one order, so a token's products have the same bits whether it is alone or beside others.
- On a Mac's GPU a step that writes for 5 to 15 users at once, and the last tokens of a prompt, choose their kernel by the number of tokens and the matrix's shape: 9 to 15 tokens no longer run as eight and a rest, and 8 no longer by the prompt's
  kernel.
- On an Apple GPU a prompt's products with a model in six, five or four bits take less time, from 49 prompt tokens on, and so does its first token. The arrangement of the kernel is llama.cpp's, credited in `NOTICE`. The products have the same bits as before; a matrix with a weight that a 16-bit float does not hold exactly, dense and lossless weights, and a GPU that does not keep a matrix's values where the kernel puts them, go by the kernel of before. Timed on an M2 only.
- A Mac's GPU writes replies to five or more users at once in less time: the weights' matrices are made where they are multiplied and no longer pass through the group's memory. No reply changes for it. Timed on an M2 only; a GPU on which these kernels do not build keeps those of the version before.
- On a Mac's GPU a step that writes and a prompt take less time: a packed weight is rounded to its 16 bits by one product and one fused step, where Metal's own conversion took most of a weight's work. The kernels are now compiled for Metal's safe math mode, so that their results no longer depend on what a Mac's own compiler makes of a sum.
- A Mac's GPU runs many more kinds of layers: linear attention with its states, Mamba-2, gated short convolutions, attention with an output gate, the MLPs' other activations, gated residuals, norms after a block, experts in a latent space, routers with a bias, and a shared expert's gate. Models that need them ran on the processor before. A model with a kind the GPU does not run yet still goes to the processor, and says which kind it is.
- On a Mac's GPU a model with recurrent layers serves several users, keeps the start of a conversation that is taken up again, and is planned with the memory its states take.
- A mixture of experts saved at kestrel, linnet or wren loads on a Mac's GPU where its experts are held by rows, as the larger ones are: it was refused.
- A quantized checkpoint that is unpacked first says how much memory its 16-bit weights need. On a Mac one whose config names no type of number was planned at twice that.
- Ergo and Inkling saved at kestrel, linnet or wren load on the processor. The load stopped at a tensor that the save holds in another order than the release.
- Fixed: a wrong reply was possible after a failed copy from the computer's memory back to the GPU. With the KV cache's
  tier in the computer's memory on (`--kv-host-memory`, on by default), a prompt whose start is held there has it copied
  back. The blocks were already findable as that start before their bytes had arrived. Where the copy failed and the
  server went on (GPU memory that ran out for a moment, as when another program takes it), a later prompt with the same
  start could go on from blocks that still held another conversation's keys and values. Blocks can now be found only
  once their bytes are on the GPU; after a failed copy the prompt is copied back again or run from its tokens. Nothing
  changes where no copy failed.
- The short names open newer releases: `qwen` is Qwen 4 35B, `nemotron` is Nemotron 3.5 Lightning and `muse` is Muse Glimmer 1.5. The releases they opened before keep their own names: `qwen3.8`, `nemotron3`, `muse-spark`. A size belongs to the family that has it, so `qwen:27b` is now `qwen3.8:27b`, and `muse:816b-a42b` is `muse-spark:816b-a42b`. Kimi K3 is past six months and is listed with the older models; its name works as before.
- The convolution of Qwen models with an n-gram embedding runs side by side over a prompt's tokens on GeForce RTX 40 cards, the L4, the L40S and an H100, where it went through them one after another. The replies are the same.
- `glyd fit` and the line a server prints as it starts name the GPU memory that the notes beside recurrent states take (`state_notes_bytes` in the JSON of `glyd fit`). It comes from what is left after every user's whole context, so short contexts have the notes too, and no context, user or level is given up for them. A GPU with nothing left keeps the plan it had.
- Every package of a release holds the file `NOTICE` beside its licence, with the credits of the work of others that is in Glyd: the tarballs, the Windows zip, the wheel, the container images and the packages of GPU kernels. The installers and `glyd update` put it beside the program (`NOTICE-engine` for the engine). Earlier releases have no such file and install as before.
- Models with recurrent layers hold less GPU memory while they guess ahead. The memory in which a wrong guess is taken back was made again for every user, at that user's first guess, and the plan did not count it. It is now made once, at the start, and the plan counts it. No plan takes a lower level or fewer users for it: on a card that the plan fills it comes out of what the plan keeps free, or the context is a few percent shorter. Where the GPU has no room for it, the start says so ("Not drafted: ...") and which options leave it; before, guessing stopped later, with one line in the log. A model at the penguin or the hummingbird level now says at the start that no reply is guessed ahead there yet.
- Installing: a person at a terminal reads a few lines instead of every step, on Linux, a Mac and Windows (`GLYD_VERBOSE=1` has them all, as a log does). On Linux and
  a Mac new terminals find `glyd` by themselves, as on Windows: the installer adds one line to the shell's startup file, says so, and `--uninstall` takes it out again
  (`GLYD_NO_PATH=1` leaves the file as it is). At a terminal on Linux, a computer without an NVIDIA GPU that Glyd can use gets the engine too, which runs models on
  the processor (slowly); before, it got the file compression alone. An NVIDIA card whose driver is not installed is said, on Linux and Windows, with what to install. `install.ps1` runs in a Windows
  PowerShell that was started from PowerShell 7 too; before, it stopped there at the check of its download. The user's PATH keeps its `%NAMES%`, and `-Uninstall`
  gives it back as it was.
- With every layer of a model sliced across the GPUs of one machine, a step of several users is now one pass of the model for all of them, as on one GPU, where each user had a pass of their own. Several prompts, or the replies in progress beside a new prompt, share a pass the same way. The replies are what one GPU gives for the same requests, except on Kimi and GLM, where some differed from one GPU's before this change too. Where a model cannot run this way (its experts kept partly in the computer's memory, `--exact` with experts), the server says so once as it starts and gives each user a pass, as before.
- On an H100 with a lossless 12-bit cache (`GLYD_KV=lossless`), a prompt's attention with heads of 256 or 512 runs on the kernel that a prompt over a 16-bit cache has there, so both caches give the same replies again. `--exact-replies` computes them as before.
- Long prompts are read faster on GeForce RTX 40 cards, the L40S and the L4: their products run on the packed weights. For most families the weights were unpacked first, for a pass of 512 to 1,024 tokens or more by the card.
- Packs made at kestrel and wren come nearer to the model they are made from, at the same size: the packer now uses every code the two layouts have, takes scales of either sign, and refines each scale it tries. This takes no level into its limits by itself. Measured against the lossless level on 96 texts, each with a start of its own: at wren the mean KL goes from 0.20 to 0.15 on Granite 4.2 3B and from 0.30 to 0.24 on LFM3 1.7B, still far outside that level's limits. At kestrel Granite gains a little (0.017 to 0.015) and still misses the limit on the same best token by 0.8 points; on LFM3 no gain is shown, and it misses both limits. Linnet's packs are made as before.
- The pack formats are unchanged, and packs you already have stay valid: they load as before and are not made again. Earlier releases load the new packs. A pack's entry in `glyd.json` says which way its codes were chosen (`"fit": 2`).
- One thing changes for the hummingbird packs of dense models you already have. Such a pack holds the embedding and the head as released, and Glyd codes these two each time it loads the pack; they are now coded the new way, so replies can differ slightly from the last release's. There is nothing to do. On Granite 4.2 3B no difference in quality was found. New hummingbird packs of Nemotron-H have every matrix but the experts' made the new way; their quality was not measured.
- At kestrel and wren, a model of which Glyd saves no whole pack is packed at each start (Qwen4 is one: `run` and `serve` say at the start that its matrices are packed as it loads), so from now on it is packed the new way. Its replies can differ from the last release's, also where the packed copy of its experts is the one you already have.
- `glyd pack MODEL OUT --level kestrel|linnet|wren` saves a model at a lossy level in a folder that `run`, `serve` and `verify` take. With `--calibrate` the model first reads some texts on the GPU, and each matrix's codes are chosen so that its products of what it was given change least. Such a pack has the size and the speed of a plain one. It is off unless asked for, and a pack without it is the same as before, byte for byte. The matrices that keep the nearest codes are printed as it packs. The command says beforehand what the pack takes on the disk, and refuses where there is no room. `glyd fit` says what a pack of the level takes on the disk (`pack` in its JSON).
- Faster: the decode steps of a sparse attention whose indexer picks the tokens (Qwen 4's full attention layers). Each
  user's picked tokens are read in parts that run beside each other on the GPU, as every other attention kind already
  reads its keys, where one block walked them 32 at a time and left most of the GPU idle.
- In the layers whose indexer picks the tokens each row reads (Qwen 4 and Qwen3.8-Flash-Next), a prompt's rows and the rows that decode read those tokens on the GPU's tensor cores, for any model of that kind with up to 16 query heads to a key-value head. The scores and sums are added in another order, so a reply may differ from the last release's in its last bits.
- The log-probabilities of a prompt's tokens (`prompt_logprobs`, a completion's `echo` with `logprobs`) are of the head's logits in fp32, no longer rounded to 16
  bits: on average they are nearer to those of the released weights.
- The log-probabilities of a prompt's tokens (`prompt_logprobs`, a completion's `echo` with `logprobs`) are made in the prompt's own passes, with the
  model's head on every row, in place of a decode step for each token: evaluation tools that score long texts finish in a small part of the time. The reply
  after them is the one the request has without the option. With `--exact-replies`, and for a model over several GPUs, a prompt is still read a token a step,
  and the server's log says so.
- Prompts that arrive together attend in one launch a layer on an H100, where each prompt waited for the one before it. Replies do not change.
- Prompts on an H100, by models packed at four, five or six bits: the large matrix products decode the weights as they multiply them, in passes of more than 64 tokens. A greedy reply can be worded differently there, because the last bits of its scores differ from before; with `--exact-replies` nothing changes.
- On an H100 several prompts that arrive together have the states of their gated delta rule (Qwen) worked out side by side, where one prompt followed another. Replies do not change.
- Faster: the first tokens of a prompt through a sparse attention whose indexer picks what each token reads (Qwen 4's full attention layers). Until a text is
  longer than what the indexer keeps (about 2,050 tokens on Qwen 4 35B) every token reads all of the text before it, whatever would be picked. Those tokens now
  take the prompt attention of other models, which reads the kept text once for many tokens, and their picks are no longer scored; the tokens after them read
  their picks as before. The arithmetic is the reference's in both ways, but the order of its sums differs, so a reply may differ in places from the release before, with `--exact-replies` too.
- `glyd-engine quality` also measures a model as the reply of a chat: the next token after 179 paragraphs of our documentation, each behind the model's own chat template. `quality --card` takes `--floor`, the lossless level measured a second time another way, prints it beside every KL, and takes a model
  whose floor on raw text is high on the chat set instead of on raw text: it gives the distance there and no verdict, because the levels' bars were taken from raw text. A card without a floor is judged as before and says that none was measured. `ship` takes the same file as `--quality-floor`.
- Room for the next tokens of a reply is found in the same time however long its text is.
- Models that look rows up in a table kept in the computer's memory (Qwen): the GPU begins a prompt's pass while those rows are gathered, where it waited for them. Replies do not change.
- `glyd run` needs no model's name. It opens a chat with the model of the last time; the first time with the one on this computer, or it asks which. Where there is none it offers a recent one that runs well here, with its size and about how long the download takes on this connection, and a small one that is ready sooner beside it where that takes more than about five minutes. Before a yes nothing is downloaded but up to 64 MB of the model's file, read to see how fast the connection is and not kept. `glyd code` with no name offers in the same words.
- The chat of `glyd run` at a terminal has a page in the browser and the API beside it, from the same loaded model, for this computer alone; its first line says the address. With no model named the page opens by itself (`--no-open`: it does not).
- `glyd run` does not take `--host`: `glyd serve MODEL --host ADDRESS` gives other computers the page and the API.
- While models are looked at and while one is loaded, a line in the terminal says what is done now and for how long. With no model named the lines about the plan are left out unless the model does not start; `glyd fit MODEL` and `glyd run MODEL` say them.
- A model whose pack is on this computer runs by its name with no connection to the Hugging Face Hub, at every level.
- What `glyd code` offers is said with the context that the model is started with.
- A token whose router scores are not numbers takes no expert in the sum of FP8 experts either, as in the other sums; and in the pick of the entries a DeepSeek-V4.1 layer attends to, a row whose scores are not numbers takes its own number of
  entries.
- The background service has the same models by their names, whatever folder it was started in.
- An adapter for the background service and `glyd code` (`GLYD_LORA`, NAME=PATH) is a folder where its path is written as one, as in `sql=./adapters/sql`; any other is a Hub id.
- A request that `glyd service` passes on to its model no longer waits for the other side's acknowledgement before the reply starts.
- On an H100 a server reads several long prompts in one pass, up to 8,192 tokens in all, where only prompts of up to 512 tokens together shared one, so that of many requests that come at once the last ones do not wait for a pass for each before them. A greedy reply can be worded differently where prompts share a pass; with `--exact-replies`, and for one user, the passes are as before.
- For these passes the server keeps at most an eighth of the conversations' memory, and where that is not enough it reads prompts as before. So it does over several GPUs, with 12-bit pages (`GLYD_KV=lossless`), with experts in the computer's memory, at the hummingbird level and for models whose attention takes more room for each token as the context grows (DeepSeek's among them).
- On an H100 the shared expert of a mixture-of-experts model (Nemotron, Qwen and others) is computed by the kernels that its other matrices have there, in prompts and in replies. A greedy reply can be worded differently there, because the last bits of its scores differ from before; with `--exact-replies` nothing changes.
- `glyd serve` where the system gives it no more threads (a container's limit of processes, `ulimit -u`) says so and ends. With one thread left of those it starts with, it stood still for ever.
- A request that comes when the system gives the server no more threads is answered 503 with `Retry-After`. Its connection was closed without an answer where none of the server's own threads was free.
- A short prompt no longer waits for the whole of a long one that is being read: the shorter prompts behind it have up to half of each pass, and the long one the rest.
- A draft model that guesses in blocks tries a shorter block for a few rounds only where the rounds it has show that the shorter one makes fewer tokens.
- An idle server no longer wakes the processor 20 times a second to see whether it was told to stop: the thread that waits for SIGTERM sleeps until the signal comes (macOS and Linux).
- Long prompts are read a little faster on GeForce RTX 40 cards, the L4 and the L40S by models that keep a small matrix unpacked, Qwen 3.8's linear attention among them. Replies do not change.
- Fixed: a model with recurrent states (Qwen 3.8, Qwen 4, Nemotron and others with linear attention or state-space layers) took more GPU memory for each user than its plan
  said, and `glyd serve` with many users and no `--ctx` could refuse to start on a card that holds them. Each layer's state was an allocation of its own, which the driver
  rounds up to 2 MiB. A user's states are one allocation now.
- Replies are faster for several users at once in the families with linear attention by the gated delta rule (Qwen 3.5, 3.6, 3.8 and 4), on servers whose steps carry no guessed tokens. That is a server of Qwen 4 at its default settings, which guesses ahead only while one reply runs alone, and any of these families started with `--no-draft` or `--exact-replies`, or at penguin, the release's own weights. Servers of Qwen 3.5, 3.6 and 3.8 at the other levels guess ahead for several users unless told not to, and run as before for now. What changed: a token no longer moves its conversation's whole state in and out of GPU memory. It leaves a short note of what it adds, and the state is written once in several tokens. Every step computes the same bits as before. The notes take GPU memory that is left beside every user's context, and up to an eighth of the memory planned for the conversations where nothing is left; where they do not fit, and for a reply alone, the state is written at every token as before.
- On such a server, but for one with `--exact-replies`, a conversation's next turn goes on from the end of a reply that a stop token or a stop string ended, also where it ran beside others. It used to read the whole reply again.
- The logits a reply's tokens are chosen from are fp32, no longer rounded to 16 bits. On large logits 16 bits gave many tokens the same value, and where
  the two likeliest were among them the lower token number decided. A greedy reply may now go another way than it did at such a place, and a reply's
  log-probabilities are nearer to those of the released weights. This holds at every level, for drafting heads too, and for sampled tokens as for greedy
  ones. A range worker's `logits: true` answers in 16 bits as before; `logits: "f32"` gives the floats.
- Many replies at once on an H100, by models packed at four, five or six bits: the matrix products of a step of 17 to 64 tokens, and those of up to 128 tokens by all but the smallest and the largest matrices, are computed by kernels made for that card. A greedy reply can be worded differently there, because the last bits of its scores differ from before; with `--exact-replies` nothing changes.
- Part of #138. Where the work between two steps on the host is a share of a step worth having, as with a small model on a fast GPU, a served model's next step is launched while the step before it is still running, and the GPU no longer waits for the host to read the last step's tokens. The engine decides by what its steps take on the machine. A step launched ahead takes the captured graphs and the pieces every other step takes; replies that repeat their prompt are still guessed ahead, several at once; and a prompt that comes while a long pass runs is in the next pass, as before. `GLYD_ENGINE_OVERLAP=0` lands each step before the next is launched. Models that read a table in the computer's memory for each token land each step first, as before.
- On an H100 a step of 65 to 112 rows, as many users with their guesses have, runs in 80, 96 or 112 rows, where it was filled up to 128. Replies are the same as before.
- On an H100 a reply step reads a conversation's keys once for its next token and the guesses after it, where it read them again for each, in models with many query heads to a key head (Nemotron, Muse, Bienenelfe), with heads of 192 (MiMo) or with attention sinks (Flint), and in the layers whose indexer picks among a conversation's tokens (Qwen 4) for as long as it keeps them all. A greedy reply can be worded differently there, because the last bits of its scores differ from before; `--exact-replies` computes them as before.
- On an H100 or H200 the launches of a reply step of up to 16 tokens, and those of a draft head's passes, are queued so that each stands ready on the GPU before the one before it has ended, and waits for that end by itself. No reply changes by a bit.
- Models of the Qwen 4 family write replies faster: around each block, the update of the model's four residual streams and the norm that follows it are one piece of work on the GPU in place of two, and so are the weights of the block's output and the
  mix of the streams. Every value they compute is the same to the bit.
- With `GLYD_ENGINE_OVERLAP=1`, a conversation moved to the computer's memory and back, which a server does where its KV cache is full, could go on without part of what it had read, and give other words. It now comes back whole. No release does this without that setting.
- `/stats` has `swap_no_room`, and `/metrics` `glyd_sequences_swap_no_room_total`: the requests sent back to wait for room whose tokens are run again only because the computer's memory for swapped requests had no room for them, though copying their cache out and back would have been quicker.
- A model whose tables are read by rows from the computer's memory (the n-gram tables of Qwen 4 and of others) keeps what the page cache holds of them across a start: the end of a load no longer drops those pages. A server started again answers its first prompts without reading the same rows from the disk once more. The weights a picture or sound tower is copied from keep theirs too. And a row that is in memory is copied at once, without asking the system for it first, which shortens every prompt and every step of such a model.
- Faster: decode steps and prompts of a model whose n-gram tables stay in the computer's memory or on its disk (Qwen 4's). A step reads the table rows of all its users
  together and asks the system for every row before it reads the first, where it read one user's after another and waited for the disk once a row.
- `glyd serve` brings a model's tables read by rows (the n-gram tables of Qwen 4 and of others) into the computer's memory behind the start, where the memory has the room for all of them and the margin kept for the system; the start says so, and says when they are in: on a cloud volume that takes some minutes, and the server is at its full speed after it. Until then, and on a computer without the room, their rows are read from the disk as before. What holds them is the system's page cache, which other programs get back when they need it.
- A server that guesses ahead with a model's draft head, or with a block draft model, runs the guesses that are most likely to be kept, over all its users: which ones ride in a step now goes by how sure the draft head is of each, where it went by how often the guesses at the same place had been kept.
- **The tray icon on Linux uses zbus 6.9.0** ([RUSTSEC-2026-0724](https://rustsec.org/advisories/RUSTSEC-2026-0724)): a message on the desktop's bus with a header field it does not know no longer cuts it off from the bus.
- Thinking that a model writes after its answer has begun is thinking. Where Gemma 4 opened its thought channel between two pieces of text, a reply's content had the words `<think>` and `</think>` in it, and whatever stood between them. The channel's text is now the reply's reasoning wherever it stands, on every API and in `glyd run`, and an empty channel leaves nothing. The same holds for the other families whose turns have marks of their own (Muse, Inkling, Beam, AliceAI, Kimi-K3), and a `<think>` that one of these models writes as plain text, in an answer about these marks or in code, stays in its answer.
- `glyd verify` takes the packs that glyd makes of Cosmos, Inkling, Ricursive and Step models at kestrel, linnet and wren. It refused them before, as if they were damaged ("tensors are not its own"). The packs were right, and nothing has to be downloaded or compressed again.
- A release whose `config.json` says something of its vision part that this version does not know runs for text. Before, `glyd fit`, `glyd run` and `glyd serve` refused the whole model for such a key, as they did for Muse Glimmer 1.5. The start says that images are off and names the keys, and a request with an image is refused with the same sentence. A key of the text model that is not known is still refused, because it could change every reply.
- At the `penguin` level, prompts of about 400 to 2,000 tokens are read faster on the L40S, and prompts of about 1,000 tokens on the L4: for matrices with many rows, the feed-forward layers' most of all, the prompt kernel works in blocks
  twice as large. On an L4 nothing changes for passes of 2,048 tokens and more, which unpack the matrix first. Replies are the same to the last digit; the other levels and other GPUs read prompts as before.
- Decoding for several users at once is faster for models with sliding-window attention (Gemma 4 and others), the more so the longer the context the server is started with. Replies are the same.
- Windows: `glyd run` and `glyd serve` with no `--port` take the next free port where 8000 is taken, as on Linux and macOS, and a taken `--port` is
  refused in words with the next one to try. Windows says "Only one usage of each socket address", which was not read as a taken port, and both ended.
- Windows: Ctrl-C stops a reply each time it is pressed. The second one in a chat ended the chat, because Windows takes a program's handler away each
  time it calls it.
- Windows: the console is told to read the colours and the progress line. A console that is not told showed their codes (`[2m`) around the thinking.
- Windows: `glyd service install` gives Task Scheduler the account's identifier in place of its name, so the task is made over SSH too, where the name was
  refused and the logon's Run key was used. Where nobody is logged on at the desktop, a standard account's command
  starts the service itself; an administrator's says that it starts at the next logon.
- Windows: the install script's `-Uninstall` takes the background service out first, as on Linux and macOS. It left the service running with `glyd.exe` in place, and the
  logon's entry that starts it.
- Windows: `glyd update` says the install's folder as it is typed (`C:\...`, not `\\?\C:\...`).
- A chat in the terminal shows a model's thinking as thinking where the model's template opens it (Granite 4.2, Qwen3.8). It was shown as the answer, with a bare
  `</think>` after it, and was sent back to the model as its own words on the next turn. All platforms.
- `glyd fit` without `--users` prints the commands that load what it planned: the plan of one chat is `glyd run`'s, and where a server would load another level or context
  (a model with recurrent states keeps more for each user) the `glyd serve` command and the chart's values are of the server's own plan. All platforms.
- A model that is on this computer runs when the Hugging Face Hub cannot be reached, with a line that says no pre-packed download was looked for. It ended with "Check the
  network connection" unless `HF_HUB_OFFLINE=1` was set. All platforms.
- Windows: `glyd doctor` says how much of the GPU other programs hold. Under the WDDM driver the free memory does not leave it out.
- On some Windows systems `glyd cluster` could not save a file in a folder it had just made: commands ended with "SECURITY_Storage: operation refused". Seen on Windows Server 2022, not on Windows Server 2025. Its files are saved there too, readable by their owner alone as before.

## v0.43.0 — 2026-12-23

- Kimi-K3, Kimi-K3.1 and MiniMax-M3.1 read images: their vision towers and projectors are read from the release, an image is resized, padded and normalized as each release's own processor does (Kimi's own size kept and its size in pixels written before its tokens, as the release's processor writes it), and an image part of a chat on the OpenAI, Anthropic or Ollama API is answered. A conversion that holds the text model alone still reads text.
- Unlimited OCR reads images, both releases: a page is read as the family's processor reads it (up to 32 crops of 640 pixels, 16 in the second release, and a 1,024-pixel overview), through the release's two vision encoders. The second release reads a prompt of several images as pages, each behind its `<PAGE>` marker, which an image part of a chat on the OpenAI, Anthropic or Ollama API writes for you; its sparse attention then reads the page the reply is on.
- A prompt that is one very long number is tokenized in time that grows with its length for the models whose tokenizer groups digits in threes from the right (Mistral Large 4, Cohere's, and GGUF files of ERNIE 5.5 and SuperBPE models). It took time that grew with the square of the length.
- GGUF files of Mistral Large 4 are read (`mistral-large4`): the text model, its latent attention's projections joined back into the release's own tensors and its learned rotary factors read back exactly. The release's FP8 matrices are what the file holds of them: bf16 in a BF16 file, or the file's quantized type.
- dots3.note reads images: the family's vision encoder, whose last layers route each patch to two of their experts, with its processor and its marks in the prompt. Audio and video are not read.
- Embeddings of images: an embedding release with a vision tower (Nemotron 3.5 Embed) gives vectors of images, and of images beside a text, on `/v2/embed` (`images`, and image parts of `inputs`) and in vLLM's chat form of `/v1/embeddings` and `/pooling` (`messages`). An image is read at the release's own size.
- Inkling 2 (both sizes) reads images: a picture is read at its own size, up to the server's image bound (`--image-pixels`, 1,048,576 pixels by default), and a transparent one is laid on gray squares, as the release's processor does.
- Step 5 reads images: a picture is read as a 728-pixel overview and, where it is large or long enough, crops of 504 pixels in rows, each with its marks in the prompt, as the family's processor does. A picture that would be read as more than 96 crops (a strip a few pixels high) is refused in words.
- Cosmos3 and Alpamayo 2 read images: Cosmos3-Edge and the two Alpamayo 2 Edge releases by their SigLIP 2 tower and its projector, Cosmos3-Nano and Alpamayo 2 Super by Qwen3-VL's tower with its deepstack mergers, each read from the release. An image is resized as the release's processor does, and its tokens take the three positions of the release's rotary. A conversion that holds the text model alone still reads text. An image part of a chat on the OpenAI, Anthropic or Ollama API is answered.
- Granite Docling reads pages: its vision tower, its connector and its density router are read from the release. A page is cut into the tiles its processor cuts it into and the whole page beside them, 64 tokens a tile or 256 for a dense page, as the release's router picks from the page itself; `"mm_processor_kwargs": {"fine_route": true}` (or `false`) sets the route of a request's pages, as with vLLM. A page part of a chat on the OpenAI, Anthropic or Ollama API is answered.
- An image whose sides differ more than 200 times is refused in words by every model that cuts an image into tiles, as it was by the others: resized to a tile's width it could take many times its own size in memory.
- Ling 3 and Intern-S2-Mobius read images: their vision towers (the Qwen-VL one; Ling 3's with the projector its release keeps apart) are read from the release, an image is resized and normalized as each release's own processor does, and its tokens take the release's positions, which Ling 3 lays about the image's own. A conversion that holds the text model alone, such as a GGUF, still reads text. An image part of a chat on the OpenAI, Anthropic or Ollama API is answered.
- GGUF files of Nemotron 3.5 Embed (architecture `mistral3`, `attention.causal` false) are read and served on the embedding routes. The file holds none of
  the release's prompts: put `query: ` or `passage: ` before the text yourself.
- GGUF files of ModernBERT models (`modern-bert`) are read, embedding models and rerankers, with mmBERT's tokenizer (`mmbert`).
- GGUF files of Apertus 1.5 run (`apertus`).
- GGUF files whose rope is scaled as Llama 3's is run: the scaling is read back from the table of frequencies the file holds. They were refused before.
- A GGUF that names a token ending a message with a tool call (`eom_token_id`) stops there too, as its release does.
- GGUF files of EmbeddingGemma 2 (architecture `gemma-embedding2`) are read: the text encoder, its pooling and its projection from the file, served on the
  embedding routes. A GGUF holds none of the release's prompts: put a task's prompt before the text yourself.
- GGUF files of Gemma 4 run: their tokenizer kind (`gemma4`) is read, which every such file has and which was refused before.
- Encoder models of ModernBERT's class are served: embeddings on `/v1/embeddings`, `/api/embed` and the other embedding routes, and rerankers on `/v1/rerank`
  and `/v1/score`. Every token reads every other, within a window on both sides in the sliding layers.
- A reranker whose score head is in its checkpoint (`*ForSequenceClassification`, with no sentence-transformers modules) is read, and one whose pairs are its
  tokenizer's two texts.
- An embedding model or a reranker published in float16 or 32-bit floats is run: its matrices are rounded to bf16 as they are read, and the start says so.
- A truncation saved in a release's `tokenizer.json` no longer cuts an input without saying so: a text is read whole up to the model's own length, and a longer
  one is refused or, where the request asks for it, cut.
- An embedding model's or a reranker's start no longer times a text reply or readies drafting for one.
- Bienenelfe's releases under its newer model type (`bienenelfe1`, as Bienenelfe-Mini is published) are run, and their GGUF files read (architecture
  `bienenelfe1`): the layers of `kolibri1`, which its maker renamed.
- GGUF files of Hy4 are read: its maker's own (`hyv4`) and those of llama.cpp's converter (`hy_v4`), their projections and experts split back into the release's own tensors. Files of Hy4 Flash are still refused by name: their converter stores two norms' weights as one product.
- `GLYD_BACKEND=NAME` with a package of kernels that does not run on this computer's GPU is refused before a model is planned or downloaded; it was refused once the plan was printed.
- `glyd run` says that there is no pre-packed download only where the model is still to be downloaded; it said so of one already on the computer too. `glyd doctor` says which models its layout line is about.

## v0.42.0 — 2026-12-22

- A model whose release-format (MXFP4) experts are partly kept in the computer's memory gives the same reply whichever experts the processor computes on a
  Blackwell GPU too (compute capability 12.0), as on the 30 and 40 series, and `--exact-replies` is no longer refused for it there.
- `glyd doctor` says that a slow link on a rented or virtual machine is its host's, and what an AMD GPU needs; a driver that does not answer is named as the
  GPU's, whoever made it; a token held back from a plain http address says which address.
- Fixed: on a computer with NVIDIA's driver and no GPU, or with `CUDA_VISIBLE_DEVICES` empty, `glyd run`, `serve` and `batch` stopped with "CUDA error 100" where `glyd fit` planned
  the model on the CPU. They run it on the CPU backend and say why; `--device gpu` still refuses.
- `glyd doctor` names the processor on Arm computers and on Windows, and the kernel's version on Windows and macOS: it said "unknown" for them.
- One `glyd` program can hold the kernels of both NVIDIA and AMD GPUs, or fetch the one package this computer's GPU takes: it finds at the start which
  vendor's GPUs are here. The releases have NVIDIA's packages only; AMD's are made from source (`GLYD_HIP=1`, or `GLYD_HIP=also` for both). (#160, #184)
- A GPU that uses the computer's memory (DGX Spark, Jetson, AMD processors with a GPU in them) is planned by what the system can give, with a margin
  kept for it. The driver's own count left out the files the system holds in memory, so a model that fits could be refused. `glyd doctor` says whose
  memory it is and how to raise the limit. Written from the vendors' and other engines' documentation; not run on such a computer yet. (#188)
- `glyd` for AMD GPUs can be built with its container image by the release pipeline (`-f task=rocm`, Linux x86_64). It is not in a release yet: it has not
  run on an AMD card. (#184, #258)
- The development build for AMD GPUs (`GLYD_HIP=1`) runs on the engine's own kernels alone, with no GPU library beside it, and is built
  for the Instinct MI300 series as well as the Radeon RX 7000 and 9000. It has run in an emulator and on no AMD card yet. (#183)
- Glyd's GPU code now comes in packages, one for each kind of GPU. The installers and `glyd update` install a small program and
  fetch the one package this computer's GPU takes; a computer with no network installs it from a file. `glyd backend list` shows
  what each is worth here, asked in processes of their own, so one that crashes takes nothing with it, and `glyd doctor` says which
  is used (docs/backends.md). (#160)
- A model that no longer loads goes on with the package of kernels that loaded it before, and where none of a new version's kernels
  run on the GPU, the service starts its models with the program the update replaced, and says so. (#160)
- Glyd's engine runs on NVIDIA Turing cards with tensor cores: the T4 and the RTX 20 series (checked on a T4). The products run in fp16 on the
  tensor cores; a row or a column with a value fp16 does not hold is computed without them, whatever runs beside it. The kernels that take
  more than a Turing block's 64 KiB of shared memory have smaller shapes. The installers, `glyd doctor` and `glyd fit` take such a card; Volta
  and Pascal are still refused in words. (#190)
- On Windows the background service no longer opens an empty terminal window on the desktop for each model it loads (closing that window ended the model).
- Fixed (Windows): a downloaded model is found wherever `glyd` is started. Glyd stored models under the user's folder (`%USERPROFILE%`) and looked for them under `HOME`, which Windows seldom sets: a command found them only when it was run in the user's own folder, and the background service, which starts elsewhere, not at all ("no such directory, and not a model on the Hugging Face Hub"). In earlier versions, set `HF_HOME` to the full path of `.cache\huggingface` in the user's folder.
- Glyd has an icon: `glyd tray` puts it in a Mac's menu bar, or in the system tray of Windows and of a Linux desktop. Its menu shows what the background service is doing and
  opens the chat page, loads, unloads, keeps loaded, downloads and deletes models, sets how long an idle model stays and which model a request that names none gets, and
  starts or stops the service. It is a small program of its own beside `glyd`, with none of the engine in it, and asks the service over this computer's own address with this
  account's proof (docs/tray.md). (#585)
- The background service has the chat page too: `http://127.0.0.1:11434/chat`, with every downloaded model to choose from. (#585)
- `default_model` in the config file names the model of a request that names none; `glyd config set KEY VALUE` and `glyd config unset KEY` change one key of the file and leave
  its other lines as they are; `glyd service start`, `restart` and `login on | off` start the installed service, start it again, and say whether it starts at login. (#585)
- gRPC for routers: `glyd serve MODEL --grpc-port N` also serves the gRPC services routers speak to their engines, on vLLM's published messages
  (`vllm.Inference`, `vllm.Control`: NVIDIA Dynamo's sidecar is a client of them) and Shepherd Model Gateway's (`vllm.grpc.engine.VllmEngine`), with gRPC's own
  health service. Requests take their place in the same queue as the HTTP API's, under the same key, bounds and certificate; a router reads the
  server's load, its tokenizer and its cache's events there too. What changes the server is refused there.
- `bad_words_token_ids` (words a reply may not write, as token ids) and `reasoning_ended` (what a prompt whose chat template was applied elsewhere left open of
  the thinking) on chat and completions; with `return_token_ids`, each choice's `stop_reason`, and with `logprobs` its `token_ranks`.
- Fixed: `/inference/v1/generate`: a stream carries the log-probabilities its request asks for, and `stop_reason` says the stop string or token that ended a reply
  (it was always null).
- Fixed: `--kv-events-zmq` and `--kv-events-replay`: a batch carries the data-parallel rank (0) after its events, as vLLM's does. Dynamo reads no batch without it.
- Fixed: JSON given as text inside a request's strings (a schema, a tool call's arguments) is counted in the memory held for requests before it is parsed.
- Fixed: `prompt_logprobs`: a token that is not among the likeliest listed has its rank among the 64 the GPU gives of a place, and past those the least it can be (65).
- Fixed: `glyd serve` and `glyd service` take a request whose body comes in chunks (`Transfer-Encoding: chunked`), which was refused 400. Envoy sends a body so where something in front of the server reads or rewrites it, so every request through llm-d's router, or another gateway built on Envoy that does, was refused. The chunks are read strictly: a body whose end another reader could take elsewhere is refused, and its connection closed.
- **The Helm chart makes pods for llm-d's router** (`llmd.enabled`): the label its endpoint picker knows them by, the cache's events and their replay, and a NetworkPolicy that lets only the router's pods read those. `deploy/llm-d/router.values.yaml` is the router's half.
- `glyd serve --metrics-no-auth` answers `/metrics` without the API key, for a router or a scraper that sends none; the key guards the rest as before.
- Fixed: The Helm chart's default image was 0.40.0's; it is this release's, and a check holds the two together.
- Fixed: `glyd_cache_config_info` said the number of slots as the cache's blocks where a model's sequences are slots (4, for a cache of 2,048 blocks), so a router that sizes its index of a server's cache by it kept 4 blocks of each: it says the blocks.
- **A server renders requests of every API for a router**: `/v1/messages/render` and `/v1/responses/render` beside the chat's and the completion's, with tools, as llm-d's router asks for them. A form of the reply goes along as `structured_outputs`, which `/inference/v1/generate` now takes; what token ids cannot say is named in `not_carried`, and refused there.
- `glyd serve --kv-events-replay ENDPOINT` serves vLLM's replay socket beside `--kv-events-zmq`: a router that started after the server, or missed some of the cache's events, asks for them from a number on. Where they are no longer all kept, the first batch sent holds everything the cache held, so asking from 0 gives a router the whole cache. `GET /v1/glyd/kv/events?after=0` answers the same way.
- `glyd serve` refuses `--kv-events-zmq` and `--kv-events-replay` before the model loads where the events are off or the endpoint does not read, not after.
- Fixed: a server that slept without its engine (`--sleep-level 2`, and `POST /v1/glyd/sleep` at that level) left the blocks its GPU had held in the cache's events, so a router went on sending it the prompts that begin with them. The events now say what the sleep leaves: the blocks kept in the computer's memory, or none.
- New: on a Mac, an MLX checkpoint (affine, 1 to 6 or 8 bits, groups of 32 codes or a multiple) runs on the GPU from its own codes, scales and biases. It takes the memory its files take, where it took a 16-bit model's before, and no decoded copy is written to disk. `glyd fit` counts the same bytes. A layer's experts (mlx-lm's switch layers) run this way too; they did not run on a Mac's GPU before. The CPU backend, NVIDIA GPUs and clusters still decode such a checkpoint to 16 bits.
- Fixed: on a Mac's GPU, the start line of a quantized checkpoint or GGUF file called its weights lossless. It now says they are as lossy as the file.
- Fixed: a model whose layers run more than once over the same weights (Nanbeige 4.2 and 4.3) ran them once on a Mac's GPU, and answered wrongly without a word. It now runs every pass; a looped form the Metal backend does not run is refused by name, and goes to the CPU backend.
- Fixed: `glyd batch` stopped by SIGTERM could write a request as failed that its closing server had only refused (503) at that moment, and the next run then left it out. Such a request is now in neither file, and the next run sends it.
- A restarted server can find its weights where the last one left them. `glyd serve --keep-weights MINUTES` leaves the packed weights on the GPU with a small process of its own when the server ends, and a server started again with the same model and level attaches to them. `glyd keeper` shows what is kept and `glyd keeper stop` lets it go. Linux and NVIDIA GPUs.
- A server can give its model to the next one. `glyd serve --share-weights` answers ranges of the model's files out of its GPU's memory, `glyd broker` keeps which servers have which model (and no weights), and `--load-mode stream --weights-broker URL` reads a model from those servers first, every piece held to the SHA-256 in the model's own list of its pieces. The servers, the broker and the readers share a key, `GLYD_WEIGHTS_KEY`.
- `glyd cluster`: Macs and NVIDIA machines can hold one model between them. The plan counts each machine's layers as its own GPU holds them (the Apple GPU's as the release stores them, the NVIDIA GPU's packed), at penguin, the lossless level, for the models both run. Such machines hand each other one tensor, the residual in bf16, and the two kinds of GPU round their sums otherwise, so an answer can differ from one GPU's in its last bits; the plan says so. `rangeworker --boundary residual` is that form on an NVIDIA GPU.
- `--exact-replies` holds a model on more than one GPU, its layers cut over them or every matrix sliced across them, where it was refused: a request's reply is
  the same bits as on one GPU of the same model. Matrices held as released in FP8 are refused where they are sliced (cut the layers with `--split`). (#195)
- A model with every layer across several GPUs splits its attention by heads where the heads share out among them: each GPU computes its own heads and holds
  their keys and values alone, so the KV cache is shared out as the weights are, and more users or a longer context fit. The replies are what they were. (#195)
- `glyd run`, `serve`, `batch` and `fit` take `--collectives nccl`: a model no one GPU holds has every layer across the GPUs of the computer, and NVIDIA's NCCL
  gathers their slices, whether or not the GPUs reach each other directly. NCCL is opened from the computer when asked for (Glyd ships none), and the start says what
  to install where it is not there. Glyd's own gathers stay the default. (#193)
- A pack can carry a list of its pieces and their SHA-256 (`glyd.chunks.json`, which `glyd-engine pack` and `ship` write). A model streamed with `--load-mode stream` is held to it piece by piece before a byte is used, `glyd verify` holds the weight files to it, and a download takes the pieces that the same owner's packs on this computer hold already from them, and only the rest from the network.
- A chat template that stores a namespace inside itself (`{% set ns.x = [ns] %}`), or nests one without end, is refused with an error. It took the whole stack of the thread that rendered it, and the server stopped. A request cannot bring a template; a model's own file, or one given with `--chat-template-file`, could.
- `glyd run MODEL:linnet` finds the pre-packed downloads that were made under the level's earlier name. It took them for another level's, downloaded the whole release and packed it on the machine.
- `--load-mode stream` (`glyd run`, `serve` and `batch`): a model that is not on this computer is loaded without a copy of it on the disk. Its tensors are read by ranges, several at a time, from the Hugging Face Hub, a bucket (`s3://BUCKET/DIR`, or another service that speaks S3) or a directory of a web server, straight into the memory they are packed or uploaded from; only the config, the tokenizer and the weight files' headers are written, some megabytes. A level's pre-packed repo is streamed where the Hub has one. What needs the files after the load (tables read by rows, experts kept on the disk) is refused in words.
- `glyd cluster` runs a mixture of experts whose experts do not fit the machines' GPUs: each machine keeps the experts of its own layers in its own memory, with places for the ones in use on its GPU. The plan counts each machine's memory apart, so the experts need not fit in any one machine's; `glyd fit --machine` plans the same for a described cluster. It was refused before.
- A model over several GPUs, or the machines of `glyd cluster`, gives the faster ones more of its layers: each GPU's memory rate is measured on its first use, and where they differ by more than 15% the layers are cut for the least time a token takes through all of them. `glyd fit` and the cluster's plan say the rates. GPUs about equally fast are cut by their free memory, as before.
- `glyd fit --devices LIST` plans over the GPUs it names, as `run` and `serve` load over them; before, `fit` took it for a cut with no layers to cut at and stopped with an error, or planned over all of the machine's GPUs. `run` and `serve` cut a model that no one GPU holds over the GPUs `--devices` names, without `--split`. (#194)
- The commands `glyd fit` ends with name the GPU of a plan on one of several GPUs, and the Kubernetes one numbers the GPUs as the pod sees them. (#194)
- `glyd doctor` and `glyd fit` say how the GPUs of a machine meet: directly or through the computer's memory; over NVLink, a PCIe switch, the PCIe root or across memory nodes; and the rate of a copy between them, measured once and kept in the cache. `glyd fit --json` has it as `pairs`. (#194)
- `glyd cluster up` says the links of every machine before it plans: each GPU's PCIe link, the memory nodes, the network cards and whether they carry RDMA, and the rate and the round trip between that machine and the first, measured by it over the cluster's encrypted connection as it joins. (#194)
- `glyd cluster join --from-first`: a machine that has none of the model's files takes them from the first machine, so one machine of a cluster downloads a model and the others copy it over the local network. The first machine gives them only to a machine its operator approved, and the one that takes them holds every file to the SHA-256 its join code vouches for. A copy that was cut off goes on from where it stopped, and what was taken is kept for the next start. A Mac needs `--model` for now.
- `/v1/glyd/info` on a Mac names the Apple GPU a model runs on (`device.kind` `metal`). It said "the CPU backend".
- `glyd cluster` with `--standby`: an answer in flight at a machine that does not coordinate goes on where the coordinator is lost. The client's connection stays open, and the answer goes on after the tokens it has, at the machine that coordinates next. An answer to a client connected to the lost machine itself ends with it.
- A server that nobody asks can give its GPU memory back and stay up. `glyd serve MODEL --sleep-idle-seconds 600` sleeps after ten idle minutes, and the next request finds
  the model there again: level 2 (the default) takes the whole model off the GPU and holds its compressed files in the computer's memory, level 1 (`--sleep-level 1`) gives
  the KV cache back alone. Conversations that were kept go on after the wake. `POST /v1/glyd/sleep` and `/v1/glyd/wake` do it on demand, and so do vLLM's (`/sleep`, `/wake_up`,
  `/is_sleeping`) and SGLang's (`/release_memory_occupation`, `/resume_memory_occupation`) paths, each request with the proof of the server's secret that its other management
  requests take. (#451)
- `glyd cluster`: every machine of a cluster answers the API at its own 127.0.0.1:9750 with the cluster's token, not only the first one. A machine that does not coordinate passes the request to the one that does, over the cluster's authenticated channel, and the answer back as it is made, so a client asks its own machine and changes nothing where a standby goes on in the first machine's place. The first machine (and a standby) accepts one more port for it: TCP 9742 (9775-9776 on machine 2 as the standby); `up` and `join` print the ports.
- `glyd cluster up --standby K`: machine K coordinates the cluster where the first machine is lost. It holds a copy of the coordinator, goes on once more than half of the machines no longer hear the first one, plans the cluster again over those left, and serves the same API with the same token on its own computer. The first machine, started again, follows it and stands by; a coordinator that most machines do not ask places no work, so two never do. `glyd cluster ls` says which machine coordinates and which stands by. Answers the first machine was sending when it was lost are asked again by their clients.
- `glyd cluster`: an answer that had begun when a machine, a stage or its engine was lost no longer ends with an error. The client's connection is kept (a stream says `: waiting`), and once every stage serves again, with the same plan or one without the lost machine, the answer goes on after the tokens already sent. It waits 5 minutes at most.
- `glyd cluster`: a machine that is lost while the cluster serves no longer leaves it down until it is back. After 30 seconds the machines left are planned again without it, each loads its new layers, and requests are served again with the API, its tokens and the web UI as they were (503 with Retry-After meanwhile); where the machines left do not hold the model, `up` says so and waits. A machine that is back is planned with again. A coordinator that ends on its own is started again.

## v0.41.0 — 2026-12-21

- The installer, the README and the guide say what a Mac gets now: dense models on its own GPU, the others on the CPU backend. They still said that there was no Metal backend.
- `glyd cluster up`: the plan reaches the other machines over the cluster's own authenticated connection once all are approved, so there is no plan code to paste; each machine still checks it against its own engine's plan and asks before it serves its layers (`--yes` skips it).
- `glyd fit` ends with the commands that run the plan as it is planned: `glyd serve` with the level, context, users and, over several GPUs, the cuts and the GPUs; `glyd cluster up` for `--cluster`; the Helm chart's values. They are in the JSON too (`launch`).
- `--goal latency | throughput | max-context` on `glyd fit`, `run` and `serve`: where no level is named, the level is chosen for the goal among those that load (the fastest for one user, the fastest that holds every user in GPU memory, or the longest context). With no goal: the highest level that loads, as before.
- `glyd fit MODEL --cluster 16,16,24` plans a model over the machines of a `glyd cluster` before they are joined and prints each machine's layers and bytes (a machine's free computer memory after a colon: `16:32`).
- An embedding model's vectors are also served at vLLM's `POST /pooling` and SGLang's `POST /encode`, each in its own server's answer form. They were answered 501.
- `glyd serve --rerank-answer sglang`: a reranker answers a request with `documents` as SGLang's `/v1/rerank` does, a bare list of score, document, index and meta_info. The default stays Jina's, Cohere's and vLLM's object.
- `glyd WORD` where WORD is no file and no command says so in words (`glyd version` printed Rust's own form of the error).
- `POST /v1/score` with `label_token_ids` on a model that writes text: SGLang's scoring. Each item's row is its label tokens' probabilities as the next token after the query and the item (`apply_softmax`, `temperature`, `item_first`, `return_token_logprobs`), one pass a sequence and no decode. It was refused.
- `glyd serve --kv-events-zmq tcp://*:5557`: the cache's events (blocks stored and removed, with their tokens) are published on a ZeroMQ PUB socket in vLLM's KV event format, so a router that reads vLLM's events (llm-d's KV cache indexer) reads Glyd's. `--kv-events-topic` sets the topic (default `kv@POD@MODEL`). The events must be on (`GLYD_ENGINE_KV_EVENTS=1`).
- Two builds of `glyd-engine` from one commit are the same bytes wherever they are built: the last development commands that wrote the build folder's path into the program find the source tree when they run. CI compares two builds in two folders each night.
- `glyd service`: a load that keeps weights in the computer's memory lets sleeping models go first where that memory is not free, so models that sleep never take memory a load needs.
- `--devices N` is honoured for a model that fits one GPU: `glyd serve MODEL --devices 2` runs on GPU 2 (it ran on the GPU with the most free memory, whatever the flag said), so the replicas of a model (`replicas = N`) each run on their own GPU. A GPU the driver does not show is refused in words.
- `glyd service sleep MODEL` puts a loaded model to sleep now, and `glyd service wake MODEL` loads it again and says how long that took (`POST /v1/glyd/sleep`, `/v1/glyd/wake`).
- `glyd service`: the models that sleep and their wakes are in its `/metrics` (`glyd_service_models_sleeping`, `glyd_service_sleep_bytes`, `glyd_service_wake_seconds`, `glyd_service_last_wake_seconds`) and in `glyd ps`, which lists what sleeps and how long the last wake took.
- A reply whose prompt was truncated from a text too long to tokenize whole says that its count of dropped tokens is an estimate: `"tokens_estimated": true` in `truncated`.
- A stream that goes on from another replica (`glyd service`, a model with replicas) now goes on from the reply's tokens: replies with tool calls, thinking, a grammar or `response_format` and log-probabilities are continued too (they were cut), a seeded reply goes on with the tokens one replica would have written, and `max_tokens` and the usage are the whole reply's. The engine takes the request field `glyd_resume_token_ids` for it.
- On a Mac, several requests at once are decoded in one pass of the Apple GPU: each step runs the products, the norms and the MLPs of up to eight sequences together, and each sequence's attention over its own keys and values (each sequence ran a pass of its own). Each sequence's reply is the one it gets alone.
- On a Mac, the Apple GPU has a prompt cache: a finished conversation stays in its slot in the unified memory, its next turn goes on from what it ran, and a request with the same system prompt takes that start without running it again. When slots run out, old answers go first and the last holder of a shared system prompt last (the order holds for every backend that keeps conversations in slots).
- On a Mac, the plan of a model on the Apple GPU matches what it loads: a tied output head that the release's file stores beside the embedding is counted once, and the server's own memory is planned at the measured 256 MiB (it was 1.1 to 1.4 GiB). Measured on an M1 Max with Qwen3-0.6B and Qwen3-4B. `glyd doctor` no longer says the Metal backend is not built: it says what it runs.
- `POST /v1/chat/completions/render` and `POST /v1/completions/render`: an ordinary request answered with the token-in request it lowers to (vLLM's render routes), for a tier that renders prompts and sends `/inference/v1/generate` the ids.
- An answer of a stated length (an embedding, rerank or batch answer, a non-streamed reply) is written whole by a deadline: a reader that takes it slower than `--min-read-rate` (64 KiB a second unless set; 0 turns the deadline off) is cut once it has held the answer for its length at that rate, a minute at least, and never past `--write-deadline-max` where that is set. A streamed reply is held to each write's time, as before.
- `glyd service`: a stream goes on where every loaded replica has just ended too: a replica that takes no connection is not counted as a resend, and the request waits a few seconds for one to be loaded again. Found by ending both replicas mid-reply on a real GPU.
- The config file's `devices` can be set in a model's own section, not only in `[global]`: a model's GPUs, and with `replicas` the GPUs its replicas share out.
- `POST /inference/v1/generate` streams (`"stream": true`): each event carries the ids of its own tokens in the route's shape.
- `POST /inference/v1/generate`: token ids in, token ids out, in the shape of vLLM's route of that name, for a router whose own tier renders the prompt (Dynamo, SMG): `token_ids`, `sampling_params`, `output_mode` `tokens` or `text`. Not yet: `derender`, multimodal features.
- `glyd doctor` shows the machine's links on Linux: each GPU's PCIe generation and width (and a note where one runs below what its slot allows), its memory node, and the network cards with their rates and whether each carries RDMA.
- `/metrics` says the KV cache's shape and the host tier's room in tokens for a router's endpoint picker: `glyd_cache_config_info{block_size,num_gpu_blocks}` and `glyd_kv_offload_config_info{cpu_kv_cache_size_tokens}`, in the shape llm-d and the Gateway API inference extension read from vLLM.
- A CUDA 13 engine image, `ghcr.io/surya-koritala/glyd:X.Y.Z-cuda13` (and `cuda13`), beside the default CUDA 12.9 one, for linux/amd64 and linux/arm64.
- Releases carry a CycloneDX SBOM beside the SPDX one (`glyd-vX.Y.Z.cdx.json`, `glyd-engine-vX.Y.Z.cdx.json`). `docs/verify-releases.md` states the provenance level (SLSA Build Level 2) and how it is checked, and CI builds `glyd` twice from separate copies of the source and fails where the two binaries differ.
- `glyd service --sleep-memory GIB`: a model unloaded for being idle sleeps: its weight files stay in the computer's memory within that budget (the longest asleep gives way), so the next request for it loads from memory and not the disk. `/v1/models` says `sleeping`, `/v1/glyd/service` lists what sleeps, and the `ready` event says how long it slept. Linux and macOS.
- `glyd service`: among a model's busy replicas a request goes to the one of the lowest load by what each replica says of itself (its running and waiting sequences, and its KV cache's use), not only the requests in flight to it.
- `glyd cluster up` says, while the cluster serves, when a machine stops answering and when it serves again (with how long it was out), each once, instead of only failing requests.
- `glyd service`: a streamed chat of a model with `replicas` goes on from another replica where its replica ends before the reply does: the client's stream keeps its id, with no event twice and none missing. At most two resends a request; replies with tool calls, a grammar or several choices are not continued.
- A rerank answer that echoes its documents is written once into one buffer of the size it takes, so the server holds the answer and not a second copy of every result while it is made.
- A request's body is let go once its route has read it, and what it held of the server's and its address's share of request bodies is given back then, not when the answer ends: a long reply no longer holds its request's body against the next requests of the same address.
- An embedding request of many inputs holds each input's vector as soon as its pass is done, not every token's hidden row until the last input has run: the memory a large request holds while it waits is its vectors.
- `glyd service`: `replicas = N` in a model's section of the config file runs N servers of the model, one a GPU (or the GPUs `devices` gives each), and gives each request to the one with the fewest requests in flight; a replica is loaded when the ones loaded are busy, and each leaves when idle as a model does. `glyd ps` shows each replica.
- `--key-policy` takes `requests_per_minute` and `tokens_per_minute` for a key (and for `*`, the rest): a key past either is answered 429 with `Retry-After`, the seconds until its minute ends, in the shape of the API it asked. Tokens are the prompt tokens not found in the cache and the tokens made.
- `glyd serve --served-model-name NAME[,NAME...]`: the model is served by the name given, in place of the one it was started with, in every answer, the model list and `/v1/glyd/info`; names after the first are listed in `/v1/models` as other names of it.
- A conversation's KV blocks can be sent from one engine to another (`KvTransport`, over TCP or TLS): the receiver checks whose blocks they are before it takes one, places each block as it comes, and the sender is told when all are placed. Lossless pages cross as they are held. No route of `glyd serve` uses it yet.
- `glyd cluster` reads a prompt in the chunk the engine's own plan gives the model, the one a single card's `glyd serve` reads it in, where it read 32 tokens a pass before. A long prompt takes far fewer passes between machines, and the plan prints the chunk. Every machine of a cluster must run this release: the chunk is part of the plan they compare.
- `glyd cluster`: an address that has had no connection this second is let in even where others have used the second up, so a few addresses cannot leave a new machine none; a full table of addresses makes room for a newcomer; `glyd cluster join` says for how long it asks the first machine again by itself (5 minutes).
- A text past the most this server tokenizes of one text is refused as over the context again, with `code: "context_length_exceeded"` on the OpenAI routes.
- GLM-5.3's vision-language release reads images: its vision tower (patches two frames deep, attention turned by a 2-D rotary, MLPs clamped as the release's are) and its merger into the text model are read from the release, and an image is fitted to the release's processor's canvas, its tokens between `<|begin_of_image|>` and `<|end_of_image|>`. A conversion that holds the text model alone, such as a GGUF, still reads text. An image part of a chat on the OpenAI, Anthropic or Ollama API is answered.
- `glyd cluster`: a first machine whose disk takes longer to save a join's approval than the joining machine waits for its answer no longer leaves that machine stranded. The approval is taken back unsent (the invitation kept as it was), the first machine's log says its disk was slow (`ENROLLMENT_SLOW_DISK`), and the joining machine's next try, which `join` makes by itself, is approved and answered.
- Embedding, rerank and score inputs from requests that arrive together now share GPU passes: several inputs run in one pass, inputs that arrive while a pass runs share the next one, and `--embed-batch-wait MS` can make an input wait to fill a pass (0 by default). Each input's vector is the same, bit for bit, as it gives alone.
- An embedding model that reads every token from every other (EmbeddingGemma 2, Nemotron 3.5 Embed) takes inputs longer than one prompt chunk on a GPU, up to its context: such an input runs layer by layer over its chunks. A release whose pooling leaves the prompt out (`include_prompt: false`) is now served with its prompts, its prompt's tokens left out of the vector as sentence-transformers leaves them out.
- `glyd serve --uds` also takes away a private folder that a start killed after making its socket left behind, where the folder's only entry is that
  socket of the account's own and nobody answers on it.
- `glyd cluster`: each machine reads in full only the weight files of its own layers, once the plan is known, where the model is in the Hugging Face cache and its `blobs` folder and files only your account (or root) can write, on Linux (the cache names each weight file by the SHA-256 of its bytes). What approving a machine means changes: a machine is approved on the release's names, sizes, small files and every weight file's header; the bytes of the layers it runs are checked on that machine before they load, and a wrong file is refused then, after the approval, by its name. A 59 GB release over three machines is read about a third on each, not whole on every one. A model in a plain folder, or on macOS or Windows, is still read whole everywhere; `--verify-files` reads every file at every check.
- MiniCPM-OCR reads images: its SigLIP vision tower runs in the release's "4x" mode (no window merge, a token for each block of 2 x 2 patches) with the merger into the text model, an image is cut into a thumbnail and slices as the release's processor cuts it, and the marks around it are the tokenizer's. An image part of a chat on the OpenAI, Anthropic or Ollama API is answered.
- More families put every layer across several GPUs: the Qwen3.5 layout (Qwen3.5, 3.6 and 3.8), GLM-5.3, AliceAI, ERNIE 5.5, Nemotron-H and Qwen4 now slice their matrices over the GPUs instead of loading whole on each. Experts whose first product applies the activation are split in gate-and-up pairs, and experts whose rows do not divide evenly over the GPUs are kept whole on each GPU instead of refused. On small random models AliceAI, ERNIE 5.5, Qwen4 and GLM-5.3 give the one-GPU logits to the bit; the Qwen3.5 layout and Nemotron-H differ in the last bits and give the same greedy replies.
- A model with every layer across several GPUs serves several users at once, as a model in stages does: each GPU holds every user's keys and values beside its share of the weights, `serve --users N` holds as many as fit on every GPU, and each reply is the one that request gets alone. Before, it ran one request at a time. With its experts in the computer's memory it still runs one at a time, and `fit` says so.
- A JSON request body is bounded before any route parses it: at most 2,097,152 values (413 past it) and 128 levels deep (400). Its parsed form is counted
  in the client's share of bodies and in the server's 1 GiB whole until it is answered. Everything else a request holds that is counted (an embedding's
  answer, a platform's request) now counts in that whole too, not only in the address's share.
- A text longer than twice the context (at least 131,072 tokens), or four bytes a token of that, is refused (400) and not tokenized whole: one 14 MB prompt
  held about 4.3 GiB while it was tokenized. A request that asks for truncation (`truncate_prompt_tokens`, an embedding's `truncate`) is still served: only
  the side it keeps is tokenized, and the tokens kept are the ones main kept. A text whose bound's worth of bytes holds fewer tokens than are kept is cut by
  bytes first, and its count of dropped tokens is estimated.
- Behaviour change: requests main served that are now refused. A body of more than 2,097,152 JSON values, for example a prompt of 3 million token ids or an
  object of 1.2 million duplicate keys, is refused with 413. A text past the tokenizing bound that does not ask for truncation is refused with 400.
- On Linux, memory freed after large requests is given back to the system within a few seconds of the server going idle. After eight requests of each of
  three large bodies at once, the process went from 11.4 GiB to 197 MiB.
- A model split across GPUs (`glyd serve --split`) has each stage's step watched by the step watchdog: where one passes the bound, the words and the crash
  record name the stage, its GPU and its layers, and `/metrics` has each stage's step as `glyd_stage_step_seconds`.
- A LoRA adapter loaded while the server runs is read through one handle: its folder and files are opened by name without following a link and without
  waiting, each checked to be a regular file within its size limit on that handle, and read through it within two minutes. A link, a pipe or a device put in
  an adapter file's place is refused at once, and a file system that stops answering no longer holds the load route.
- `glyd ps`, `glyd stop` and `glyd service pin` say that a service started by an older glyd is running and must be restarted, not that it is not running.
- `glyd ps` asks the models' servers side by side, 1.5 s for all of them, and lists one that does not answer as such instead of failing.
- The command `glyd cluster` prints to take the write from a model's paths checks in the command itself that each folder is a real folder and each file a
  regular file, not a link.
- `glyd serve --uds` takes away the empty private folders a start killed while making its socket left beside it.
- EmbeddingGemma 2 (`google/embeddinggemma-2`, its text) is served on an NVIDIA GPU as well as on the CPU backend: the GPU's attention reads its sliding layers' window on both sides of a token, and its per-layer inputs run on the GPU. An input is read in one pass of up to the prompt chunk's tokens.
- `glyd cluster up`: the port another machine's stage takes requests on is tried as soon as that machine's join code is pasted, and said at once where nothing answers there (a firewall that drops it); once that stage has started, a port that does not answer three tries in a row (about six seconds) stops the start, where it was tried for a minute.
- `glyd cluster`: the first request after a stage's engine stopped while the stage was idle (killed, say) is now refused as not ready (503, to be sent again), like the requests after it, instead of failing with `WORKER_LOST`; once the stage has loaded its engine again the next request is served. A streamed answer's head now goes out with its first text, so a request that fails before any text gets an error status of its own rather than a 200 with an error event.
- `glyd cluster up`: a context that does not hold every session at the level asked is refused with the longest context that does, where the cluster can run it (`--ctx N`), also where the engine would plan the model whole on one GPU at a short context; before, such a refusal named no context.
- `glyd cluster up` and `join`: the note about model files that their group or others may write gives one command that takes the write away from all of them (their folders first, then the folders' own files of your account, following no link), where it named six paths at a time and took several starts to clear.
- `/v2/embed` with `texts` and an `input_type` gives the same vector as `/v1/embeddings` with that `input_type`: the release's prompt is typed before each text and the tokenizer's special tokens are added, as the release's sentence-transformers recipe does. For EmbeddingGemma 2 this was off (cosine 0.875 to 0.979), because its chat template leaves out `<bos>` and `<eos>`. `inputs` rendered by a chat template now also get the tokenizer's special tokens where the template writes none of its own. Nemotron 3.5 Embed's vectors do not change: its template types the prompt before the text and its tokenizer adds no special tokens.
- Windows: downloading a model into a cache folder that did not exist yet failed with "Access is denied" since the
  change that takes the group's and others' write away from what a download makes; that change now leaves Windows
  folders alone, and downloads work again.
- EmbeddingGemma 2 (`google/embeddinggemma-2`, its text) is served as an embedding model on the CPU backend (`glyd serve --device cpu`): its encoder reads every token from every other, its sliding layers' window reaches both sides of a token, and its per-layer inputs and its projection after the pooling are read from the release. `/v1/embeddings`, `/v2/embed` and Ollama's `/api/embed` take its named prompts (`input_type`: `query`, `document`, ...). On a GPU it is refused by name for now: the GPU executor does not run its per-layer inputs or a two-sided window yet. Its image and audio towers are not read.
- Speculative decoding (prompt lookup and a draft model) now runs on models with Kimi delta attention (the GLM-5.3-Flash, Ling and Alice layouts, and Kimi-K3 where its experts are all on the GPU): a verify pass runs the layer's convolution and recurrence row after row as decode steps do, and goes back to the kept tokens by running them again from the state saved before the round. Greedy replies are the same tokens as without drafting.
- `glyd cluster`: model files that their group or others may write are read in full at every check (an Ubuntu login's
  umask 002 makes every file it writes so: a 59 GB release was read three times at start-up). `up` and `join` now say
  so once: how much each start reads again, and a `chmod g-w,o-w --` naming exactly the files and folders that may be
  written (a few, quoted; no command where a path cannot be named safely), which lets them be read once. Glyd's own downloads take the group's and others' write away from the files and folders they make (no right is
  ever added, so a umask of 077 or 027 stays as it was), so they are read once.
- `glyd cluster invite`, `join` with an invitation file and `approve` refuse two different releases, as `up` and `join`
  with a join code do: an invitation names the release that made it and a join request the joining machine's, `join`
  compares the invitation's with its own and the coordinator the request's when it approves, both releases named. An
  invitation made by an older glyd, which names none, is refused with "make it again".
- `--draft DIR` takes a draft model of any family glyd runs, not only Gemma 4's assistant: a smaller model with the served model's tokenizer drafts while one reply runs alone, the served model checks every drafted token, and `fit` counts its memory. A draft model with another tokenizer is refused in words.
- The container image honours the port each managed platform sets: `glyd serve` listens on SageMaker's `SAGEMAKER_BIND_TO_PORT` (wherever it is set), Vertex AI's `AIP_HTTP_PORT` and KServe's `PORT` (the last two where `--platform-routes` names the platform, or Vertex's environment says it runs there), else 8080 where a platform is named; `--port` goes over it, and a value that is no port ends the start in words. `glyd serve` with no model on the command line serves the one `GLYD_MODEL` names, so SageMaker's `docker run IMAGE serve` starts a model. The guide has a page for each platform: SageMaker, Vertex AI and KServe.
- `glyd cluster`: a stage takes its ports before its engine loads, and `up` tries its path to each other machine's stage
  then, so a port held by another program or closed by a firewall is named in seconds, not after the loads. A context
  at which the cluster cannot hold every session at once is refused with the longest context that would. A chat
  request refused for a field says which field (one the cluster does not take, one it needs, or another model)
  instead of a bare "Request refused".
- `glyd-engine bench --draft-compare` measures each load with speculative decoding and with `--no-draft`, and keeps each load's decode speed both
  ways and the speedup (`draft_speedup` in the result). `--suite draft` holds a load that writes the prompt's text out again with a change (`edit`).
- Speculative decoding by prompt lookup, with no extra weights: when one reply runs alone on a model with no draft model, the tokens that followed the
  last earlier occurrence of its last few tokens are drafted (up to 7 a round) and checked by the model in one pass. Greedy replies are the same tokens
  as without it; sampled replies keep the model's distribution. A model whose state cannot be gone back in (or whose experts are not all on the GPU,
  or that runs in stages) is not drafted, and `serve` and `run` say why when they start. `--no-draft` turns it off.
- A request may turn speculative decoding off for itself: `"draft": false` on chat and completions requests (any other value than true, false or null
  is refused). The reply's tokens are made a step each; drafted or not, greedy replies are the same tokens.
- `glyd cluster`: while a stage loads its engine again (after the engine stopped), requests are refused at once as not
  ready (503, to be tried again) instead of failing after 10 seconds as lost, and the next request after the load is
  served; the first machine learns at once when a stage stops serving and when it serves again. `join` and `up` no longer
  restart a stage's whole daemon while its engine loads again.
- `glyd serve MODEL --uds PATH` listens on a Unix socket instead of a port (Linux and macOS; refused in words on Windows). The socket is the owner's alone from the moment it exists (mode 0600), an old socket nobody answers on is replaced, a file, a link or a running server's socket at the path is never removed, and it is taken away when the server ends. The API, its key and its bounds are as over a port; every connection of the socket is one client in the shares, and the requests that manage the server stay on the server's port.
- `glyd fit` of a cluster of Macs no longer stops on a huge `--context` or `--users` (or, in a release build, wraps to a plan that fits): every byte sum saturates and fits no GPU, and a context past 2^32 tokens or more than 65,536 sessions is refused in words. A hand-written machine file whose GPU says more free than in all, more than 1 TiB, or whose computer says more than 64 TiB free is refused in words.
- A Mac's range worker whose chunk is refused after some of its passes ran puts the stage back where the chunk began, so the same chunk can be sent again; a chunk whose head is refused after it ran (logits that are not finite) says in the reply that the session takes no more chunks and must begin again.
- `glyd connect` sends `GLYD_API_KEY` to a server on this computer only once it proves this account's secret (a `glyd serve` or the service), not because its refusal reads like Glyd's; over TLS the certificate is the proof, as before.
- `glyd kv`, `glyd ps`, `glyd stop`, `glyd service pin|unpin|stop` and `glyd run` through the service send their request on the same connection the server proved the secret on, so nothing can take the port between the check and the request; and each answer is read within one deadline for the whole and at most 64 MiB (a listener that sends a byte at a time, or without end, no longer holds the command).
- `glyd service` takes a model's server only once it proves the account's secret for its port, before any key, caller line or abort goes to it.
- `glyd bench` lets the server it starts bind a port of its own (`--port 0`) and reads it from the server's log, in place of choosing a port and letting it go first.
- LoRA adapters load and unload while the server runs: `glyd serve MODEL --lora-dir DIR` names the one directory they are read from by name, and `POST /v1/load_lora_adapter` and `/v1/unload_lora_adapter` (`lora_name`, `load_inplace`; SGLang's routes too) serve or stop serving `DIR/NAME`. They are the account's own (this computer's address and the account's secret); each load is a version of its own, so requests that began with an older version end on it; an unload waits for the adapter's running requests (up to 30 s) or is refused, and a request that names an unloaded adapter is refused in words. Sizes and counts are bounded. A version loaded later lands only on the modules and ranks of the adapters the server started with.
- The self-benchmark (`POST /v1/glyd/capacity/benchmark`) counts as users only requests that generate: a client that asks for the model list, the Ollama list or a count of tokens no longer ends it early, with `force` or without.
- `glyd cluster`: Macs of unequal memory get stages in proportion to each one's own free memory; before, every Mac was planned with the least free memory of any of them, so a Mac with more took the same layers as the smallest. A machine file may give each GPU its own computer's free memory (`"ram_free_gib"` of a GPU).
- `glyd cluster`: the model files are read once. Each machine keeps every file's digest with its device, inode, length and modification and change times (from the open file, on a local Linux filesystem known to keep fine change times, for a file nobody else can write) in its private state directory, and reads again only a file whose stamp changed, before a stage loads, after it loads and at a saved restart; before, each stage read the whole release twice more after `up` or `join` had, about five minutes each for 59 GB. `--verify-files` reads every file at every check. `up` makes the join codes when the operator presses Enter on the first machine, which is done once every other machine has read its files and asks for its code, so a code's five minutes are not spent reading (with `--yes` they are made at once, as before).
- `glyd cluster up` and the guide say what lossless means across machines: the answer is the whole model's in one process at the cluster's prompt chunks (the rows between stages are the bf16 rows one process keeps there too), and can part from one card's `glyd serve` answer at a near tie, since that reads a prompt in other chunks.
- `glyd cluster`: the local chat listener takes as many connections at once as the cluster serves and queues (18), and answers one past that with 503 and `Retry-After` instead of closing it unanswered; before, it took 4 for all local callers together.
- `glyd cluster`: a client that closes its connection during a long prompt ends only its own request; the engine finishes the step it is on and gives the session back. Before, the stage's engine was killed after 3 s and the stage refused every request until its machine's `join` was started again.
- `glyd cluster`: a stage whose engine stopped (it died, or stayed silent past the 75 s bound of an engine call) starts a new one by itself and serves the next request, with no `join` started again; after four stops in ten minutes the stage ends as before.
- `glyd cluster`: the plan check each machine shows covers every machine's address, so a plan whose addresses were changed shows another check and is refused, not a READY that fails later or a false "cannot reach".
- `glyd cluster up` refuses, before any stage loads, a plan that holds fewer sessions at once than `--sessions` asks (a long context at a lossy level, where every session's keys and values do not fit beside the layers) and says how many fit; before, the stages were started with every session and the first one ran out of GPU memory while it loaded.
- `glyd cluster up` and `join` print the ports each machine must accept and from which machine, and `up` no longer says READY while a path a request takes is closed (the last stage connects back to the first machine's stage, which a firewall can block): each stage tries the next stage's ports, `up` tries each other machine's, and a closed one is named by machine, address and port.
- `glyd cluster` serves as many requests at once as its sessions on stages that take more than half of a machine's free memory: a stage's memory is held once, for every session, and a request holds only its own. A request that comes while every session is taken now waits its turn (in order, at most 16 waiting, 8 of one client, for at most 60 s) instead of failing; past that it is answered 503 with `Retry-After`. A session is given back however its request ends, the client leaving included.
- `glyd cluster up` and `join` now say why a stage did not load, in the engine's own words (for example a GPU allocation that did not fit), where they said only "did not load; see its daemon.log" and the log said nothing; the stage's log carries the same line.
- A Mac's stage of a pipeline (`glyd-engine rangeworker` on the Apple GPU) now samples: temperature, top-p, top-k and
  min-p are drawn by the same sampler as on an NVIDIA GPU, and a stage holds two sessions at once (`--sessions 2`), so a
  cluster of Macs is not greedy only and serves two users. At a long context a chunk
  longer than a pass the Apple GPU finishes in time runs as several passes instead of being refused.
- `glyd-engine fit MODEL --machine FILE` plans a machine file of Apple GPUs (a cluster of Macs, as `glyd cluster` writes
  it) instead of refusing it: one stage a Mac on the Metal backend, sized as that backend holds the model (a release's
  own weights, f16 and f32 matrices as f32, a save's packs as saved), keys and values in f32 for every session, and the
  process's own, within each Mac's working-set limit and its free memory less the margin kept for the system, counted
  once. Every weight is resident; a model that does not fit is refused with each stage's numbers.
- `glyd cluster`: every machine reports back, over the cluster's own authenticated channel, a check of the plan it serves (its level and layout, every stage's layers and the model files), and the first machine issues a request to a stage only while that stage says the plan it expects (before READY, after a saved restart, and after one machine restarts alone; until then a request is refused as not ready). `up` refuses to start where one differs, naming what that machine loaded and what it planned. A plan changed on its way to a machine no longer gives a cluster at mixed levels, or one whose every request fails with no cause. The check is each machine's own word: it catches a machine that holds another plan, not one that misreports what it runs. The plan carries every stage's layers, so `join` refuses a different split at once. Both machines print the plan check.
- `glyd cluster`: a saved restart of a cluster no longer fails now and then. Each restarted machine's stage starts a new registry epoch (one each 6 seconds), which withdrew the stages seen ready before it: `up` now says READY only once the coordinator would issue every stage in one view, and a stage waits for the first machine however late it starts (it failed after 15 seconds, so machines started in another order, or slowly, never became ready).
- `glyd cluster`: a mismatch of model files names the files that differ (different bytes, or only on one machine) instead of 12 characters of two digests; a join code for more than 8 machines is refused as it is read; the link probe reads the running program (on Linux `/proc/self/exe`) and takes its digest when the daemon starts, so replacing the program on disk no longer fails every probe until a restart.
- `glyd cluster up` and `join` on a Mac report its Apple GPU as the engine's Metal backend sees it (its name, its memory shared with the
  computer, Metal's working-set limit, and what a stage may take now within it) instead of asking `nvidia-smi`, and the planner is given
  them as Apple GPUs. A cluster that mixes Macs and NVIDIA machines is refused in words before anything starts (their stages hand each
  other the model's activations in different forms); start it with machines of one kind. A machine whose
  code names one kind of GPU while its engine describes stages on the other is refused by name.
- `glyd-engine rangeworker` runs its range of a model's layers on a Mac's Apple GPU (the Metal backend), so a Mac can be a stage of a
  pipeline. Its boundary is one bf16 tensor of hidden rows a step (`describe` says so), its device the Apple GPU with its memory and
  working-set limit. Verify chunks are refused in words on a Mac. `glyd-engine rangecheck --workers`
  checks it on a Mac: the stages in one process and as worker processes against the whole model on the Apple GPU. A failed or
  late pass on the Apple GPU ends the worker after its reply, so a cluster sees a lost worker it can start again.
- On a Mac, the Apple GPU backend can now hold part of a model: a range of its layers (the first stage embeds the tokens, a middle stage
  takes the hidden rows of the stage before, the last runs the final norm and the head), with the weights and keys and values of its own
  layers alone, at the release's own weights and at a save's levels. Stages hand each other one bf16 tensor of hidden rows a step; a
  model cut into stages gives the whole model's greedy tokens (its logits differ from the whole model's by the boundary's rounding to
  bf16). This is the groundwork for a Mac taking part in `glyd cluster`; nothing a user runs changes yet.
- `glyd cluster up` and `join` serve the compressed levels across machines: `--model NAME:LEVEL` names penguin, kestrel, linnet or wren, and with none named the planner picks the best level the machines hold together (never hummingbird). Every machine prints the level, loads its own layers at it, and refuses another level, layout or set of files with both machines' named. Penguin's coded FP8 and 12-bit forms run across machines as well. Drafted steps are used at linnet only.
- Ergo's and ERNIE 5.5's GGUF files are read as llama.cpp's converter wrote them, which is not the release: Ergo's converter folds each residual
  gate into the norm after its block, and ERNIE 5.5's stores each layer's mix of the attention heads as one matrix; neither can be split back into the
  release's tensors. Glyd runs the model the file holds (its outputs are the release's to a small rounding) and says so: `glyd fit`, `glyd run`,
  `glyd ls`, `glyd show` and the server's `/v1/glyd/info` call the weights the converter's merged form, not the release's, and name where the
  release's own weights are. The support table's GGUF column says the same of the two families.
- GGUF files with MXFP4 tensors are read (the format of the Hub's Ergo files): each block is decoded to the values llama.cpp computes from it.
- The ERNIE 5.5 pre-tokenizer of GGUF files (`ernie5`) is read.
- `glyd-engine ggufmap` takes `--record DIR` (a GGUF's header recorded as a test fixture, a split file's parts as one) and finds a stack of experts
  each stored turned.
- `glyd cluster`: the link probe no longer refuses to run from a program file over 128 MiB (every release's engine build is about 260 to 270 MB, so the probe failed there each time). The program's digest is read in pieces with no size limit, once per process.
- The self-benchmark (`POST /v1/glyd/capacity/benchmark`) no longer starts beside a request that was just accepted (it counts a request from the moment it arrives, not from its first step), and a user who arrives while it runs ends it at once: the user is answered as usual and the benchmark answers the rounds it measured, the last marked `"yielded": true`.
- `glyd cluster` refuses a stage whose boundary would not fit a step's message (a total width past 2^20, or a prefill chunk past 64 MiB) when the stage starts, instead of failing every request; the range worker refuses token ids past the vocabulary or past 32 bits rather than cutting them; a release named by another machine's code is printed escaped.
- `glyd cluster up --machines N` sets up two to eight machines (one stage each), each running `glyd cluster join`, and the layers each serves come from the engine's own planner: every machine reports its GPU and free memory, and each asks its engine `fit --machine` of the same machines. A plan the cluster does not run yet (experts or layers in the computer's memory, layers split across GPUs, a model one GPU holds) is refused in words before anything starts, and stages whose engines describe different boundaries are refused with both machines named.
- `GET /v1/glyd/status`'s `capacity` has a `profile`: what a step costs on this server and model, fitted from its own steps (a decode step's time by rows and KV tokens, the prompt tokens a second), and a decode step's time at one row and at the most rows for each length, for a fleet planner.
- `POST /v1/glyd/capacity/benchmark`: a short self-benchmark, the account's own route, that fills the capacity profile before users' requests come (refused while requests run unless forced).
- `glyd connect --tls-ca FILE` finds a server that serves HTTPS (`--tls-cert`), checking its certificate against the authority in FILE, and prints `https://` lines that name the file to trust.
- `glyd cluster up` and `join` show a 128-bit cluster check (32 hex digits) in place of 64 bits, and a `--state-dir` that is refused no longer leaves empty folders behind.
- `glyd cluster up` and `join` refuse two machines on different Glyd releases at the start, naming both (one release across a cluster, as RELEASING.md's rule for releases side by side says).
- `glyd cluster` serves every model layout the engine cuts into stages across machines, not only the Qwen3.5 layout: each stage hands the next the tensors its engine describes, and every stage admits exactly that shape. A layout whose later stages need the token ids (Hunyuan's, Qwen3.8-Flash-Next's) is refused when the stage starts, before it loads a weight.
- `glyd-engine rangeworker` (one range of a model's layers as a process, `glyd-range/1`) now loads every model layout that `serve --split` cuts over GPUs, not only the Qwen3.5 layout: the plain dense kind, the described layers with and without experts, Kimi-K3, GLM-5.3-Flash, DeepSeek-V4 and the others. `describe` lists the tensors a stage hands the next (`boundary.tensors`) and whether a later stage needs the chunk's token ids (`boundary.tokens`). A model whose layers are not cut into stages is refused at start, with the reason.
- `glyd kv save NAME` and `glyd kv restore NAME`: save a conversation's KV blocks to a file of `glyd serve --kv-file-dir`, and restore them, from the command line (the routes `POST /v1/glyd/kv/save` and `/restore`, signed as `glyd stop` is).
- `glyd kv` sends the API key and the conversation only to a `glyd serve` of this account: it first asks `/health` for a proof of the account's secret, which `glyd serve` now gives, and refuses any other program on the port (an older `glyd serve` too: restart it with this version).
- Windows: `glyd service install` returns when its output is piped (`| Out-File`) after it falls back to the Run key; the service it starts no longer holds the caller's pipe. Its "did not answer" message names the service's log there, not `schtasks`.
- A request cancelled by its id (`/v1/glyd/requests/ID/cancel`), by a cancel of every request, or by its client leaving now ends with the finish reason `cancelled` (Ollama's `done_reason` too) instead of `stop`, so a client can tell a cancel from a natural end.
- The guide's first-run page has an MLX column: for each family, whether its MLX checkpoints (the Hub's mlx-lm and mlx-vlm conversions)
  load: run on an Apple M4 against MLX's own logits (MiniCPM), read from their recorded headers to what the family's description reads
  (GLM, Mellum, LFM), refused with the reason (Inkling: experts without biases; Dory: its products joined), or not checked yet.
- On a Mac with Apple Silicon, `glyd run` and `glyd serve` run dense models on the Apple GPU through the new Metal backend (the
  engine's own kernels, compiled when it starts; nothing to install): on Granite 4.2 3B its logits are within 0.5% of the CPU backend's,
  with the same greedy tokens. `--device metal` asks for it,
  `--device cpu` for the CPU backend. The plan stays within the GPU's working-set limit. Models with other layer kinds, and the lossy
  levels, still run on the CPU backend.
- MLX checkpoints of vision-language releases and of mixtures of experts load: mlx-vlm's names (`language_model.model.`) are read as the
  release's, a stack of experts in mlx-lm's switch layers is read an expert at a time, a depthwise convolution in MLX's channel order is read at
  the release's shape, the norms the Qwen3.5 layout's MLX conversions store as one plus the release's value are taken back to it, and a
  module's own bits are found where the block names it by its path in the text model (GLM-5.3-Flash's mixed 4, 5 and 6 bits). The text
  model runs; the vision tower of such a checkpoint is in MLX's own layout and is not read, which `run` says. Checked on an Apple M4:
  MiniCPM-V 4.7's 1B MLX release at 4 bits on the CPU backend gave MLX's own logits of the same checkpoint within 1.5% of the largest logit
  (MLX computes in bf16), the same greedy token at all 16 positions.
- On a Mac, `glyd doctor` and `glyd fit` name the Apple GPU as Metal reports it: its unified memory and its working-set limit (the
  memory Metal recommends a program keep on the GPU, and how to raise it).
- Platform routes (`--platform-answer-bytes`): on a busy machine a request could stop the engine's scheduler, after which every request waited
  for ever; the scheduler now reads a counted reply's count once a step. A counted reply whose count stops coming (its request's thread gone) is
  ended with an error after 30 seconds instead of holding its place.
- Images: a very long, thin picture no longer gets more patches than the vision tower is sized for. Muse Spark and Muse Glimmer could give a
  1 x 50,000,000 picture over 450,000 blocks where the tower allows 4,096; the Qwen-VL-style towers could pass their bound when `--max-pixels`
  is set near the processor's least. The longer side is now cut to the blocks that fit, and a picture no grid fits is refused.
- Nemotron 3.5's vision-language releases read images: the RADIO vision tower (a learned position table resized to the image, learned rows before the patches, layers over the whole image) and its pixel-shuffle projector are read from the release's config, and an image is sized to the release's processor's grid of patches, its tokens between `<img>` and `</img>`. An image part of a chat on the OpenAI, Anthropic or Ollama API is answered.
- A GGUF file whose metadata claims more layers or experts than the file's tensors could hold is refused at once, naming the key. Before, a crafted file of a few hundred bytes could keep `glyd` busy for minutes and take gigabytes of memory while it read the file. The reader also refuses a tensor with a dimension of 0, tensors whose data together is larger than the file's data, and a tensor of an unknown type with more elements than its data could hold.
- Mistral Large reads images: its Pixtral-style vision tower (attention turned by a 2-D rotary over the whole image, gated MLPs) and its projector are read from the release's config, an image is resized as the release's processor resizes it, and each row of an image's tokens ends with the break mark the release's template expects (the last with the end mark). An image part of a chat on the OpenAI, Anthropic or Ollama API is answered.
- A machine file that gives a free-memory figure near the top of a 64-bit number no longer stops `glyd fit` with an overflow (found by the fuzzer).
- A cluster's pipeline can have three to eight stages: each stage between the first and the last takes the layers' output from the stage before and passes its own to the next. The answer is the same tokens as the whole model in one process (checked through three stages on a small random model). Drafting stays with two-stage pipelines.
- Hy4 reads images: its vision tower (a learned position table resized to the image, layers over the whole image) and its merger, whose rows end each line of the image with a token of their own, are read from the release's config, and an image's tokens take their rows and columns as positions in the text. An image part of a chat on the OpenAI, Anthropic or Ollama API is answered.
- Muse Glimmer reads images: its vision tower, adapter and projection (the same tower as Muse Spark's) are read from the release's config, and an image part of a chat on the OpenAI, Anthropic or Ollama API is answered. Before, the tower was left unread and images were refused.
- LoRA adapters: `--max-loras N` holds N adapters on the GPU at once and `--max-cpu-loras M` keeps M in the computer's memory (vLLM's flags); the others are read again on a thread of their own when a request asks for one, held to the files served. An adapter is copied into a slot when a request of it begins and stays at least `--lora-min-slot-ms` (500 ms); a request whose adapter would need more slots than there are waits while the requests behind it whose adapters are on the GPU go first. Both counts default to every adapter given.
- `glyd cluster` runs the cluster tool's commands inside `glyd`: `glyd cluster up --model M --machines 2` on the first machine and `glyd cluster join --model M` on the second, `glyd cluster ls` to list the members, `glyd cluster leave` to leave, and every other command of the `starlings` program under the same words. A machine still joins only with a one-time invitation and after the operator approves its key's fingerprint on the coordinator. A stage's engine is `glyd` itself. Existing Starlings state directories are used as they are. Still two stages and the Qwen3.5 layout only.
- `POST /v2/embed`, Cohere's embedding route as vLLM serves it: `texts` or `inputs` of text parts, `input_type` (a prompt the model names), `embedding_types` float, base64, binary and ubinary, `output_dimension`, `truncate` and `max_tokens`. It answered 501 before.
- Embedding, rerank, score and classify answers are bounded and counted: each is estimated before it runs (every vector at its longest as JSON) and refused past `--max-client-answer-bytes` (128 MiB unless set, 413), what it holds counts in its address's share of request bodies (`--max-body-bytes-per-address`, 429 past it) until it is written or its client is gone, and it is written a piece at a time. A client that never read its answers could make the server hold gigabytes. Vectors as JSON numbers are now written in their shortest exact form, in exponent form below 1e-4 (`1e-7`, where it was `0.0000001`).
- `/v1/embeddings` takes `input_type`, the name of one of an embedding model's prompts (for example `query` or `document`; `passage` is taken for `document`), put before each text, as vLLM's `/v2/embed` and NVIDIA's embedding API take it. Nemotron 3.5 Embed is served (its base-model checkpoint was refused at packing) and its vectors match its reference implementation's: lowest cosine 0.9998 over seven inputs.
- `glyd serve --users N` on the CPU backend holds N conversations at once (4 by default, as on a GPU), each with its own keys and values; a step runs their tokens one after another, so each reply is what it would be alone, and the speed is shared between them. Before, the CPU backend served one request at a time.
- Platform routes (`--platform-answer-bytes`): a request whose answers pass the budget now stops within two tokens of each of its sequences however
  busy the machine is. The engine makes no more than two tokens of a counted reply before they are counted; before, a loaded machine could let the
  steps run on until the request's own `max_tokens`.
- A model of the described layers with experts (Granite 4.2's MoE layout, Mellum 2.1 and the other families read from their description) is now cut into stages over a machine's GPUs where one GPU does not hold it and the stages hold every expert, instead of staying on one GPU with its experts in the computer's memory. `serve --split` takes such a model too. A plan that fits one GPU does not change.
- The pre-packed `glyd/Qwen3.8-27B-kestrel` download now loads, on one GPU and with its layers cut into stages over several: its files name the text model `model.layers.*` while its config names it `model.language_model.*`, and the loader now reads the files' names ("no tensor model.language_model.layers.0.linear_attn.in_proj_qkv.weight" before).
- `serve` of a model at a lossy level cut into stages over several GPUs now holds `--users` sequences at once where they fit beside the stages, as penguin's stages do; before, such a server ran its users one after another. Where they do not fit, it holds one and `fit` says so.
- The CPU backend runs the lossy levels: `glyd run MODEL:kestrel --device cpu` (and `:linnet`, `:wren`, and a saved directory at any of them) packs the model at the level as for a GPU, or takes the pack from the cache or the Hub, and decodes its packs to bf16 as it loads, so the replies are the level's. The weights take two bytes a parameter on the CPU whatever the level, and twice that while they load; `glyd fit` and the plan line say so. Hummingbird stays the GPU's and is refused in words.
- A model of the described layers (Granite 4.2, Mellum 2, Domyn Edge and the other families read from their description alone) that one GPU does not hold is now cut into stages over the GPUs of a machine of several, at penguin and at the lossy levels, instead of keeping its last layers in the computer's memory on one GPU while the others hold nothing. On one GPU its plan is unchanged. `fit`'s placement no longer calls a plan with layers in the computer's memory "the whole model".
- `--cpu-threads N` sets the threads of the CPU backend (`--device cpu`, or a computer with no GPU): every product of a step is split over at most N threads; with none given, the computer's cores, as before. The replies are the same bits whatever the count. Before, the flag was taken and left unread on the CPU backend.
- The multi-GPU guide says what has now run on four real GPUs (four A10Gs with no peer access): a model cut into stages serving four users at once, and which families' layers put across the GPUs give the one-GPU answer to the bit.
- `serve --split CUTS --devices GPUS` holds `--users` as the planner's own cut does: where each GPU holds its stages with every user's keys and values, several users run at once. Before, a cut given by hand served one user at a time whatever `--users` said.
- `glyd service`: each caller now has its own share at the model's server (connections, request bodies, media decoding, a platform request's bytes, background responses) instead of every caller behind the service counting as one client. The service tells the model's server the caller's address in a signed `X-Glyd-Caller` line that the server reads only from this computer's own address and with this account's secret; a line a client sends is dropped. The service's own request id is now `svc-` and 128 random bits, not a counter.
- `glyd serve` and `glyd service` refuse (400) a request whose request line or a header holds a bare CR, LF or NUL, or whose header line is folded onto the last; `glyd serve` also refuses a head line that does not end in CRLF. A client could otherwise slip a header past `glyd service` inside another header's value.
- Hy4's vision-language release (`tencent/Hy4`, `hy_v4_vl`) is described: its text model is read as Hy4's first release is, and its vision tower and drafter are left by name. It was refused because its config repeats its text model's keys at the top.
- Beam's replies: its analysis channel is the reply's thinking (`reasoning_content`), no longer part of the answer, and the answer is its final channel's text.
- AliceAI's replies: its thinking (`[COT_START]` ... `[COT_END]`) is split from the answer, and its tool calls are read, so a request with tools is served (with `tool_choice` "auto"; a required or named call is refused in words, as no grammar is made of its calls).
- An Unlimited OCR release whose config was re-saved by transformers' own class (its text model in `text_config`, as `JW-Hubs/Unlimited-OCR-W4A16-GPTQ` has it) is described as the original release is; it was refused for keeping its text model there.
- Alpamayo 2 Edge for Robotics (`alpamayo2_edge_robotics`) is described: the text model of its vision-language model runs as Alpamayo 2 Edge's, so it answers questions about its prompt in text. Its vision tower and its action expert (the waypoints) are left by name.
- The family Aleph-Alpha renamed from Kolibri to Bienenelfe is called Bienenelfe in the README's table, the guide and the GGUF reader's messages. Both Hub ids, `Aleph-Alpha/Kolibri-1` and `Aleph-Alpha/Bienenelfe-1`, keep working; the architecture is still `kolibri1`.
- `glyd batch --against URL` sends a key only where it is asked to: `--api-key-env NAME` sends the key the variable NAME holds, and
  `OPENAI_API_KEY` is read for OpenAI's own API (`https://api.openai.com`) alone; `GLYD_API_KEY`, `VLLM_API_KEY` and `OPENAI_API_KEY` are no
  longer sent to whatever server is named. A key goes over https or to this computer; over plain http to another computer only with
  `--send-key-over-http`. It is never written to the output or errors file, or said on the standard error.
- `glyd serve` gives each client address a share of what it holds: `--max-connections-per-address` (a quarter of the connections by default) and
  `--max-body-bytes-per-address` (256 MiB of the 1 GiB of request bodies); 0 is no share, for a proxy that is every client's one address. One client address
  is an IPv4 address or an IPv6 /64 (`--ipv6-share-prefix`), an IPv4 address mapped into IPv6 being its IPv4 address; the TLS handshakes' share counts
  addresses the same way. The connections are sized from the open-file limit, which is raised to the hard limit at the start and said there; where the
  listener is full the kept connection that has waited longest gives way, keeping its place until it has closed. A request without the key, where its route
  needs one, is refused before its body is read.
- `glyd service` bounds the connections it answers at once (1,024, or fewer where the open-file limit is lower), with a share for one client address
  (`--max-connections-per-address`); past either a connection is answered 503 at once and the service goes on. A thread the system will not start no longer
  ends the accept loop: that connection is answered 503 and the next is served. `GET /health` says the connections open, the bound, and whether it is full.
- `--drain-delay SECS` on `glyd serve` and `glyd service`: on SIGTERM `/ready` answers 503 for that long while every request is still served, then the drain
  begins. From then on every answer says `Connection: close`, and kept connections that wait for a next request are closed when the drain begins, so a client
  reconnects to a ready replica instead of meeting 503.
- `GET /health_generate` is no longer counted as a request in flight, so a deep probe does not keep an autoscaler's in-flight signal above 0.
- A media URL's fetch has one deadline for the whole of it, its redirects and its body with it (`--image-fetch-timeout`, 30 s): five slow redirects
  took 10.8 s of a 2 s limit before, and now end at 2 s. A request's URLs together have twice the time (60 s), where a prompt's 32 could take
  an hour and a half; at most 5 redirects are followed; and a client that disconnects stops its request's fetches.
- Images and clips of audio are decoded within one budget of the server's memory, `--media-memory BYTES` (a quarter of the computer's memory, at most
  4 GiB). Each item's cost is read from its file's header before it is decoded, so a small PNG that would inflate to half a gigabyte takes its share
  first or is refused: a caller (the address it connects from, never its token) holds at most a quarter of the budget and half of the decodes that
  run at once (half the cores, 1 to 8); an item past a caller's share is refused 413, one that finds no room within 10 s 429 with `Retry-After`. A
  clip's resampling is held to 512 M multiplications and its length to 60 s by its header, before it is decoded. A client that disconnects stops its
  request's decoding.
- A request's status and its cancel by id (`/v1/glyd/requests/ID`, `/v1/glyd/requests/ID/cancel`, SGLang's `/abort_request` with a `rid`) answer the
  key the request was made with alone: to another key, or a request with none, the id is not there (404, as an id no request has), so one caller
  behind a proxy that gives each its own key can no longer end another's stream. Reply ids no longer count the server's requests: a completion's,
  a Messages request's and an Ollama request's are 128 random bits (`chatcmpl-` and 32 hex digits) unless the request names its own `request_id`,
  which is now its key's own. Requests that send no key are one scope among themselves, as before.
- The Responses API's store of responses is off unless the operator turns it on (`--responses-store N`; 0 where not given, as vLLM's and
  SGLang's are): keeping users' conversations is the operator's choice. Before, it kept 1,024 by default. With it off, `store` is false in every
  response, `previous_response_id` is 404 and `background` 400, each saying so.
- The Responses API runs a request in the background (`background: true`, as vLLM does): it is answered at once `queued`, read by its id
  as it stands (`in_progress`, then `completed`, `incomplete`, `failed` or `cancelled`), and `POST /v1/responses/ID/cancel` stops it. It
  needs the response to be stored, and is not streamed; at most 256 run at once, 64 under one key the server verified and 16 from one
  client's address (an IPv6 one by its /64), and its bytes, with the turns it goes on from and its prompt, count toward
  `--responses-store-bytes` from before it runs.
- A stored response that a bound let go is answered 404 with which bound (`--responses-store-ttl`, or the room of newer responses), to a
  read and to `previous_response_id`; another key is told nothing more than for an id never given.
- `/metrics` says what the store of responses holds and what its bounds let go: `glyd_responses_stored`, `glyd_responses_stored_bytes`,
  `glyd_responses_background`, `glyd_responses_evicted_total{why}`.
- The docs say what a continued response reuses (the earlier turns' KV blocks, through the prefix cache) and that with several replicas
  a conversation's requests must go to the replica that answered it.
- `previous_response_id` goes on from at most 32 bytes of turns a token of the context (at least 64 KiB): a longer chain is refused (400)
  before it is read. Its turns are shared with the store, not copied.
- `glyd serve --platform-routes vertex,kserve` turns on the routes managed platforms call, beside SageMaker's `/invocations` and `/ping` (on as
  before): Vertex AI's prediction route (`{"instances": [...], "parameters": {...}}` to `{"predictions": [...]}`, each instance a chat, a completion
  or TGI's form) and health route at `AIP_PREDICT_ROUTE` and `AIP_HEALTH_ROUTE`, on `AIP_HTTP_PORT` (on by themselves where Vertex sets
  `AIP_PREDICT_ROUTE`); and KServe v2's model metadata, model readiness and inference of text (`/v2/models/NAME`, `.../ready`, `.../infer`, in
  KServe's and Triton's shapes). With no flag and no platform environment the routes are as before. None of the three platforms has run it yet.
- A prediction or an inference holds at most `--platform-answer-bytes` of answers (32 MiB where not given), counted as each token's text,
  log-probabilities and ids are made: past it the request stops within a token and answers 400 naming the budget; one client's requests hold at most
  4 budgets, all of them 16. Its instances run under its X-Request-Id or 128 random bits, never the server's count of requests. `prompt_logprobs` is
  not answered on these routes.
- A prediction's `parameters` (and an inference's fields beside its texts) are at most 64 KiB (413 past it) and kept once, each instance's request made
  as it is about to run; what a platform request holds beside its body is counted in its address's share of bodies.
- A conversation's KV blocks can be saved to a file and restored after a restart (llama.cpp's slot save, in this engine's forms): `glyd serve
  --kv-file-dir DIR`, then `POST /v1/glyd/kv/save {"name", "messages" | "prompt", "cache_salt"}` writes `DIR/NAME.glydkv` with the longest start of
  the conversation the server holds (its token ids and its blocks as the host tier of KV pages holds them), and `POST /v1/glyd/kv/restore {"name"}`
  puts them back in the host tier, so the next request that begins with them has them copied back instead of run again. A file of another model,
  revision or level is refused by name. The routes are the account's own (this computer's address and its secret in X-Glyd-Auth); a name cannot
  leave the directory; files are written owner-only and whole, and a link at a name is not followed.
- The Helm chart scales replicas by load (`autoscaling.enabled`): a KEDA ScaledObject over the server's own signals in Prometheus (waiting sequences, waiting uncached prompt tokens, KV cache use, requests in flight, time to first token), or a plain HPA over the same signals as pods metrics; up fast, down slow, a floor and an optional band. `autoscaling.scaleToZero` lets the count reach 0 behind KEDA's HTTP add-on, whose interceptor holds requests while a replica starts. The guide lists the cold starts recorded so far. Run on a single-node k3s cluster on the CPU backend; not yet on GPU nodes.
- Rolling upgrades: the rule of which releases may serve side by side behind one gateway (RELEASING.md, and the guide's Kubernetes page), checked in each release's CI run by serving the release before beside the new one (`scripts/release_skew_check.sh`: the contract, every metric family, every `/v1/glyd/info` field, the answers' keys); and `deploy/replace_check.sh`, which replaces every replica of a Helm release under a steady load and fails on any request not answered whole (on a single-node k3s cluster on the CPU backend: 60 streamed requests, none failed).
- A Helm chart for `glyd serve` on Kubernetes (`deploy/helm/glyd`; the guide's page "Kubernetes: the Helm chart"): one model a release on GPU nodes from the release's image, the model by name with a cache volume, the API key, a Hub token and TLS files by their Secrets (none in the values), probes on `/health` and `/ready` with an optional deep probe on `/health_generate`, a drain on SIGTERM behind a preStop wait, a disruption budget, HTTPS with certificate reload and client certificates, an optional ServiceMonitor, alerts with a runbook, and a Grafana dashboard. The pods can be a LeaderWorkerSet of groups of one; groups of several nodes wait for `glyd cluster`. Run on a single-node k3s cluster on the CPU backend; not yet on a GPU node.
- `/metrics` has each scheduler step's figures, for a fleet planner: `glyd_step_duration_seconds` and `glyd_iteration_tokens_total` (histograms),
  and the steps' prompt tokens, rows that decode and the KV tokens those rows read (`glyd_step_*_total`); a request's time by phase under vLLM's
  names (`glyd_request_queue_time_seconds`, `_prefill_`, `_decode_`, `_inference_`); sequences sent back by why
  (`glyd_sequences_sent_back_total{reason}`: room, priority, memory, taken_back); and the KV and expert caches' bytes now and as planned. `/stats`
  has the same step figures (`step`, with the last step's) and `sent_back`.
- How many more users fit now: `/v1/glyd/status` has `capacity` (`by_length`: for the longest sequence one holds and for 32,768, 8,192 and 2,048 tokens
  below it, the more sequences of that length the KV cache and the free places hold beside the running ones), and `/metrics` has
  `glyd_capacity_sequences{tokens}` and `glyd_sequences_most`.
- A caller's `tracestate` goes on with its `traceparent` into the request's spans, which carry the request's id (`gen_ai.request.id`); `glyd service`
  passes both, and the request's id, to the model's server.
- Every answer carries `X-Request-Id`, the refusals before a request is read whole and `glyd service`'s own answers included, and the access log's line
  says the request's tokens (`tokens=412/96`) and is written for those refusals too.
- `--enable-log-requests` and `--enable-log-outputs` (vLLM's flags, off by default) write each request's and answer's body on the standard error, cut at
  `--max-log-len` characters (2,048). They hold the users' text; no header is ever written.
- `--exact-replies` is one mode for every model on one GPU: a reply is the same bits alone, beside other requests, asked again, as a
  next turn, or sent back to wait and run again (for room, a higher priority, or the KV cache made smaller). The plain dense family keeps
  it batched as before; every other model (experts, recurrent layers, latent and compressed attention, sliding windows, picked keys, FP8 as
  released, the hummingbird level) now takes it one a pass, where it was refused: prompts run one a pass and nothing is kept for a next
  turn, so it serves fewer tokens a second under load. The server says which way at its start. A model that reads images or clips is served for
  its text alone with the mode, a request with an image or a clip refused 400 in words. Still refused at the start, in words: a draft model,
  more than one GPU, an expert cache that has the computer compute some experts, layers in the computer's memory, 12-bit KV pages, LoRA
  adapters (docs/serve-api.md, Exact replies).
- `glyd service install` on Windows no longer needs an administrator: the scheduled task is made for your account's logon alone (from
  Task Scheduler's XML), which a standard account may make, where `schtasks /SC ONLOGON` made a task for every user's logon and was
  refused outside an elevated window. The task also has no time limit (Task Scheduler's default ended it after 72 hours), starts
  and stays on a laptop's battery, and runs at normal priority. Where Task Scheduler still refuses it (a policy), the service
  starts at logon from your Run key instead; `glyd service uninstall` removes either.
- `glyd batch MODEL IN OUT` runs a file of requests in OpenAI's batch format (one JSON object a line: `custom_id`, `method`, `url`,
  `body`) through a model loaded as `glyd serve` loads it, and writes each answer, by its `custom_id`, to OUT in the batch output
  format; requests that fail go to an errors file and the run goes on. A run that was stopped and is started again sends only the
  lines not yet answered, so no line is written twice. Chat completions, completions, Responses, embeddings, rerank and score;
  `--by-prefix` runs lines that begin alike together; `--against URL` sends the file to a server that is running; exit status 0
  when every line is answered, 2 when some failed, 1 when the run did not finish. See docs/guide/src/batch.md.
- A step watchdog: a scheduler step that runs past `--watchdog-timeout SECS` (300 s, or twenty times a pass of the whole context at the rate prompts run
  here, where that is longer; 0: off) ends the server with exit status 5 for its supervisor to start it again, after `/ready` answers 503 `stuck` and the
  crash record is written. `/metrics` has `glyd_step_seconds` and `glyd_watchdog_bound_seconds`.
- An embedding, rerank, score or classify request takes at most `--max-client-batch-size` inputs (2,048) and `--max-client-batch-tokens` tokens of them
  (300,000); past either it is answered 413.
- `GET /health_generate` runs one probe at a time and keeps its answer for 5 seconds, so frequent probes add no work; it answers 503 at once, with how
  long, where a step in flight has run 20 seconds or more.
- `glyd serve` and `glyd service` serve HTTPS on their own port: `--tls-cert FILE --tls-key FILE` (PEM; TLS 1.2 and 1.3), every route on the one listener.
  `--tls-client-ca FILE` checks the clients' certificates against an authority, `--tls-client-auth required` (the default with an authority) or `optional`.
  A renewed certificate is loaded on SIGHUP or when the files change, with no restart: new connections get it, open ones and their streams keep theirs.
  An expired certificate, one not valid yet, or a key that is not the certificate's stops the start with the file's name and what is wrong. The flags have
  environment forms and config-file keys (`tls_cert`, `tls_key`, `tls_client_ca`, `tls_client_auth`).
- Plans on the dynamic route (the penguin level of the families it runs, and the hummingbird directories it loads) hold what the executor takes
  for its work, measured: 1.5 GiB, and for each user 16 MiB and 64 bytes a token of its context, in place of 3 GiB less the reserve and a
  twentieth of the GPU's free memory. On an L4, MiniCPM-V-4.7-1B for 4 users at 32,768 tokens was planned with 3.6 GB of work besides its vision
  tower's room, where the engine held 0.45 GB; it is planned with 1.7 GB. The room given back goes to the context where the room bounded it,
  and to the experts a mixture keeps on the GPU.
- A server's plan holds every user's recurrent states beside one user's context in the KV pools, as the engine makes them. Models with
  states (Qwen4, the Qwen3.5 layout) served to several users were planned with one user's states, and a plan the GPU only just held was
  refused after the load: Qwen4 at wren on an L4 for 4 users at 4,096 tokens stopped after an 11-minute load, its pools 178 of a context's
  256 blocks. `serve` and `fit --users` now plan a shorter context where the users' states leave less room, or refuse before anything loads,
  saying the users (`... takes about 22.4 GiB of GPU memory for 8 users at 4096 tokens of context ...`).
- A server's context is cut to whole blocks of its KV pools (16 tokens, 64 where a model's indexer keeps an entry every 4 tokens): a context
  the room chose, such as 5,319 tokens, left the pools a block short of it and the engine refused the plan after the load.
- With `GLYD_ENGINE_BATCH_PREFILL=0` a request sent back to wait, for room or for the KV cache made smaller while another program wants the GPU's memory, runs again as it first ran: its prompt as a prompt and each token it wrote a step, as `--exact-replies` already does. Its reply is then the reply alone, bit for bit, on every model on one GPU. Before, the tokens it wrote were read again in one prompt pass, which can round their sums otherwise (the Qwen3.5 layout's and latent attention's kernels do), and a reply could part from the reply alone where two tokens were near level. With default batching a request sent back still reads its tokens in one prompt pass, and docs/serve-api.md now says so.
- `fit`'s lines agree with its plan where they did not:
  - A release whose hummingbird directory its first run makes, on a machine where that run cannot make it (no level loads for the pass that
    counts its experts' use: Qwen4 on an 8 GB laptop GPU), says the hummingbird level does not fit, and why, where it listed a plan of it
    under "Plan: none fits". Its ladder no longer says the model loads at hummingbird after a yes: `run` takes a hummingbird directory that is
    not made only where the level is named.
  - `fit --machine m4max-64g` plans the levels of the dynamic route on the Apple GPU, as it plans the other levels there; it said "the 0 GPUs
    here have 0.0 GiB free" and "0.0 GiB of memory is free" under a header listing the GPU with 44.0 GiB free.
- Hummingbird's experts are rounded by GPTQ where the corpus pass kept their inputs, which it now does whenever `glyd run` or `glyd serve` makes a model's hummingbird directory: each expert's `gate_up` with its error fed back over its inputs (each token weighted by its router weight), its `down` over its neurons. At the same bits and memory the level's KL from penguin falls from 0.196 to 0.163 on granite-swash-3b-a600m and from 0.886 to 0.504 on Mellum 2.1, and from wren from 0.388 to 0.332 on Qwen4-35B-A3B; none passes the level's quality bar yet, and the level is still taken only when it is named. The pass keeps 2 x the hidden size bytes a token a layer while the directory is made (2.3 GB for granite-swash-3b-a600m, 4.0 GB for Mellum 2.1, 5.1 GB for Qwen4) and deletes them after; the pack takes much longer (granite-swash-3b-a600m: about 9.5 minutes on 8 cores where it took 38 s; Mellum 2.1 about 40 minutes and Qwen4-35B-A3B about an hour on a 64-core machine other work shared). A directory says which rounding made it (`experts.rounding` in its glyd.json); `glyd fit DIR` and `glyd ls` say it too. Directories made before load as before, as nearest rounding's.
- Granite Swash's release with experts runs at the hummingbird level, its experts read from the stacks it stores them in: `glyd run ibm-granite/granite-swash-3b-a600m:hummingbird` makes its directory on the first run (about a minute on an L4) and runs it from 1.4 GiB of GPU memory. Its quality fails the level's bar (KL 0.19 from wren over the fixed prefixes, the best token wren's at 79%).
- Mellum runs at the hummingbird level: `glyd run JetBrains/Mellum2.1-12B-A2.5B-Instruct:hummingbird` makes its directory on the first run (about 5 minutes on an L4) and serves it from 5.1 GiB of GPU memory, where wren takes 6.4 GiB. Its quality fails the level's bar: KL 0.99 from wren over the fixed prefixes, the best token wren's at 69%.
- `glyd run MODEL:hummingbird`, `glyd serve MODEL:hummingbird` and `glyd fit` now take a mixture of experts of the described layers' families, Flint first: its routed experts at 2 or 3 bits by their use, every other weight lossless, the directory made by the first run at the level with no Python. `fit` lists the level for every such model and the planner takes it only where it is named. A model whose experts the level does not take (experts every token takes beside the routed ones, experts normed by their own weights) is refused at it in words. On an L4, `glyd serve RecursiveSI/flint:hummingbird` made the directory in 24 minutes, then started in 52 s from 15.5 GiB of GPU memory, where no block level of Flint fits a 24 GB card whole; its quality fails the level's bar (KL 0.86 from wren over the fixed prefixes, the best token wren's at 66%).
- `glyd serve` gives the expert cache's GPU places back while another program wants the memory: a mixture of experts whose experts are in the computer's memory keeps half as many of them on the GPU, then a quarter (never fewer than the experts a token takes), and copies the others in as they are asked for, as on a smaller card; this comes before the KV cache is made smaller, sends no request back, and leaves every reply as it was. The places are as many as loaded again once the program has let the memory go. `memory.pressure` in `/v1/glyd/info` has `expert_cache_bytes` and `expert_cache_planned_bytes`, and `glyd ps` says what the expert cache holds now and as loaded.
- A.X-K2's GGUF is read (`axk2`, its maker's IQ4_XS file): the product of the queries and their output gate, which the release holds by blocks and
  the file as its two blocks that are not zeros, is put back in its columns with the zeros between (a new form of join in the GGUF table, for any
  family whose parts each fill their own columns), kv_b is joined back as GLM-5.3's is, and YaRN's mscale_all_dim is read as DeepSeek's converter
  writes it. The file's description and tensors are the release's; its tokenizer (the `axk2` pre-tokenizer) and chat template are the release's.
  The model is as lossy as the file is, and decoded to bf16 it takes about 1.4 TB.
- `glyd-engine ggufmap` finds a release's tensor the file stores in parts (each part in every column, or in its own), and says where a config key it
  picked shares its value with another key of the file.
- Small faults of an end-to-end audit of v0.39.0, made right:
  - `glyd ls`: the level column is as wide as its widest level (`gguf q4_k_m, lossy`, `MLX affine INT4 (groups of 64), lossy`), so the size and the repo stay in line.
  - The line `fit`, `run` and `serve` say of a quantized checkpoint names what its own form stores: a bitsandbytes checkpoint's said "zero points (MLX's: biases)", which it has neither of; it says its 4-bit codes and the block maxima that scale them (8-bit: its codes and each row's scale), MLX's its scales and biases, AWQ's and GPTQ's their zero points.
  - install.sh no longer says it installs the engine "and its GPU library" (the engine runs its own kernels, and `--engine=cpu` has no GPU in it). With `--engine=gpu` where no GPU answers, it ends saying that, and that `glyd run` uses the CPU backend until one does, in place of "Next: glyd run granite4.2:3b".
  - A second `glyd update` while one is downloading says only that another update is downloading; it first called the running download "cut off".
  - A flag a command does not take is refused in words that begin the same whether another command takes it or none does (`glyd run: --port is not a flag of this command ...`); `glyd update --users` names the commands that take the flag, and `--offline`'s help says what it does to `glyd update`, not only to models.
  - `/v1/glyd/info`'s `memory.pressure.sent_back` and `/v1/glyd/status`'s `gpu_pressure.sent_back` count the requests sent back to wait when the KV cache is made another size (they stayed 0 while the log said so).
  - The first `/v1/glyd/status` read has every key of `machine` (null until the first sample), not six fewer.
  - The start line of a reranker or an embedding model names the route it answers (`POST /v1/rerank`, `/v1/embeddings`) in place of a chat page, which a model that writes no text has no use for.
  - `glyd rm REPO` takes out the planning folders `glyd fit` made for the repo (`gguf-plan/` and `quantized-plan/`).
- Audio input through the API, for Muse Spark (the one family whose audio tower the engine runs): an OpenAI chat message's `input_audio` part
  (a WAV file in base64) or vLLM's `audio_url` part, and Ollama's `images` carrying a WAV file, are read as clips. A clip is decoded in the engine
  (PCM of 8, 16, 24 or 32 bits or float, any channels averaged), resampled to the tower's 24 kHz in the engine's own code (torchaudio's windowed
  sinc, vLLM's resampler) and placed in the prompt as the release's processor places it: a token every 80 ms between `<|soft_audio_start|>` and
  `<|soft_audio_end|>`. A clip may be 60 seconds and 25 MB, a prompt may carry 16 (`--limit-mm-per-prompt '{"audio": N}'`); MP3 is refused in words.
  `/v1/glyd/info` says how a clip is read (`modalities.audio`), and `capabilities` lists `audio`. Anthropic's Messages API has no audio block.
- `towercheck` reads WAV files at any usual rate (resampled to the tower's) and in more formats.
- GGUF files of IQ3_XXS and IQ3_S tensors are read, decoded at load to llama.cpp's values and held as bf16 like the other quantized types (as
  lossy as the file, and said so). Whole tensors of unsloth's Qwen4-35B-A3B UD-IQ3_XXS file decode to llama.cpp's values bit for bit: all 48
  IQ3_XXS and 40 IQ3_S tensors (23.6 billion values). An IQ3_M, IQ3_S, IQ3_XS or IQ3_XXS file is taken after Q3_K_M where no file is named.
- A repo of GGUF files that was pulled once is found with `--offline` (or `GLYD_OFFLINE=1`, `HF_HUB_OFFLINE=1`) by `glyd pull`, `run`, `serve` and `fit`, under either of its names, `ORG/NAME-GGUF:Q4_K_M` or `ORG/NAME-GGUF`. Before, a GGUF download did not pin the repo's snapshot to its name, so an offline lookup found nothing: `glyd pull ORG/NAME-GGUF:Q4_K_M --offline` said "not a Hugging Face name" and `glyd pull ORG/NAME-GGUF --offline` said the repo was not on this computer, with the file in the cache. The download now pins it; a repo pulled by an earlier release is pinned by pulling it once more with the network (nothing is downloaded again). A named quantization that is here is read with no word to the Hub, and with the Hub not answering the file that is here is used. `--offline` is also applied before the model's name is read, so `glyd fit MODEL --offline` no longer lists the Hub for a repo of GGUF files or a quantized checkpoint.
- GGUF files of IQ4_XS and IQ4_NL tensors are read: each tensor is decoded at load to the values llama.cpp computes from its blocks and held as bf16,
  as the other quantized types are (the model is as lossy as the file; `run`, `serve`, `fit`, `glyd ls` and `/v1/glyd/info` say so). Whole tensors of
  A.X-K2's IQ4_XS file (its maker's, the only GGUF of that family on the Hub) decode to llama.cpp's values bit for bit: all 61 IQ4_NL tensors and 674
  IQ4_XS ones, three expert stacks of 3.76 billion values among them. Of several GGUF files of a model, an IQ4_NL or IQ4_XS one is taken after Q4_0
  and before Q3_K_L where no file is named. A.X-K2's GGUF is still refused, now for its form alone: it stores the release's one product of the
  queries and their gate as two tensors.
- A development command for adding a family's GGUF form: `glyd-engine ggufmap GGUF RELEASE` aligns a GGUF file's tensors to the release it was converted from, compares them by range reads of both (nothing is downloaded), and prints the table row's exceptions and whether the file reads with no row, with those exceptions, or has tensors that match nothing it knows.
- `fit`, `run` and `serve` count the tables a model reads by rows from its files on the host (Qwen4's n-gram table and embedding, 39.1 GiB) at every level, not only at penguin and hummingbird: a lossy level's plan now has them among its weights (`tables_bytes` in `fit --json`), `load.lockable_bytes` and `page_cache_bytes` are what the load maps, and with `--load-mode lock` the plan refuses a machine whose memory cannot hold them locked (Qwen4 at wren on a machine with 28.6 GiB free: 45.1 GiB needed). Qwen4's block levels are said at their own bits a weight (wren 4.7 bits, where the tables among the parameters made it 2.9).
- The plan counts the GPU memory a vision tower takes while it reads an image of the most pixels, which the engine keeps free beside its caches from the load on: Qwen4's tower 0.15 GiB at 1,024 image tokens, at every level. A plan that the tower's room does not leave room for is shortened or refused at plan time: MiniCPM-V 4.7 35B-A3B on a 24 GB card now plans 13,722 tokens of context at wren, its tower of slices taking the room of its thumbnail and slices.
- `fit` plans a hummingbird level without writing anything into the cache: a published codes pack's meta.json read from the Hub, and the directory a release's first run would make, are held in memory. The guide's fit calculator now shows Qwen3.8-Flash-Next's hummingbird level as `fit` does.
- A model no builder takes is now read from its files when its config loops the whole stack of layers (`num_loops`, with `skip_loop_final_norm` saying whether the final norm runs between the passes): the layers run that many times, each pass's attention with keys and values of its own. Of the 165 fixtures the tests hold, 20 now read from their files exactly as their family's builder describes them, 3 more than before (Nanbeige 4.2 and 4.3 and their small model); none is read differently.
- GGUF files are read from llama.cpp's standard metadata keys and tensor names, aligned to the family's own description, so a family whose converter writes only those needs no table row of its own; the 29 families' rows now hold only their exceptions. A file whose architecture has no row and does not align is refused naming the tensors and metadata keys that did not.
- A model no builder takes is now read from its files when its config names Granite's four multipliers (`embedding_multiplier`, `residual_multiplier`, `attention_multiplier`, `logits_scaling`): the embedding, each part's output, the attention's scores and the logits are scaled as the config says. Of the 165 fixtures the tests hold, 17 now read from their files exactly as their family's builder describes them, 9 more than before (Granite 4.1 and 4.2 dense, Granite Swash dense, their GGUF and decoded releases); none is read differently.
- ModelOpt's FP8 checkpoints (a scale a tensor, `quant_algo` FP8, named in `hf_quant_config.json` or the config) are decoded at load as compressed-tensors' FP8 is, and `fit` says the model is as lossy as the checkpoint. NVIDIA's Cosmos3-Edge-FP8 was planned as the lossless release and then refused at its first FP8 matrix.
- A streamed reply whose call stands with no `<tool_call>` around it (Cosmos3-Edge writes `<function=NAME>` alone) is read as a call, as it was when not
  streamed: it was sent as text with the finish reason `stop`. A streamed call that the reply ends without closing is closed, its arguments one JSON object.
- A forced call's text value ends where the reader ends it: a value the model ran on past `</parameter>` was read as a value and a second, empty call.
- A streamed chat reply's chunk now carries one `tool_calls` entry for each call: a call's id and name and the arguments that come in the same chunk are one entry, as
  OpenAI and vLLM stream them. LlamaIndex reads only the first entry of a chunk, so its streamed agents lost the arguments' `{` where a forced call's start and its first
  arguments came together, and failed on the call's arguments as not JSON.
- `glyd pull` takes a repo of GGUF files as `glyd run` does, under either name: `glyd pull ORG/NAME-GGUF:Q4_K_M` downloads that file (with the repo's card and license files) and decodes it into the copy a run reads, and `glyd pull ORG/NAME-GGUF` takes the file a run takes. Before, the first was refused as "not a Hugging Face name" and the second as having "no safetensors weights". The pull ends with what was made and says it is as lossy as the file; `glyd ls` lists it and `glyd rm` takes it out. A second pull or run of a GGUF repo whose file is here says it is downloaded already, not "downloading", and a pull of a quantized checkpoint (MLX, bitsandbytes and the others) that was downloaded already now says the model's license too.
- A chat template that takes some reasoning efforts and refuses others is given the nearest it takes, with no flag: Qwen4's takes `low`, `high` and
  `xhigh`, so OpenAI's `none` and `minimal` are thinking off, `medium` is `high` and `max` is `xhigh`, where they were a 400 from the template before.
  `--reasoning-effort-map` still goes over it effort by effort, and `/v1/glyd/info`'s `defaults.reasoning_effort_map` says the table requests are served with.
- GGUF files of IQ2_XXS, IQ2_XS, IQ2_S, IQ1_S and IQ1_M tensors are read, decoded at load to llama.cpp's values and held as bf16 like the other
  quantized types (as lossy as the file, and said so): every IQ type is now read. Whole tensors of unsloth's Qwen4-35B-A3B UD-IQ2_XXS and UD-IQ1_S
  files decode to llama.cpp's values bit for bit: all 48 IQ2_XXS, 40 IQ2_XS, 24 IQ2_S, 48 IQ1_S and 16 IQ1_M tensors (47.2 billion values). IQ2 and
  IQ1 files are taken last where no file is named, after Q2_K. ERNIE 5.5's GGUF is still refused, for its form and its MXFP4 experts.

## v0.40.0 — 2026-12-10

- Ling-3.0-tiny (`inclusionAI/Ling-3.0-tiny`) describes and `glyd fit` plans it at penguin (10.6 GiB on an L4 or an RTX 4080 SUPER at 8,192 tokens). Before, every command refused it on eight config keys that no code reads, the release's own included (`use_nGPT`, `up_proj_norm`, `value_norm`, `scale_router_input`, `use_kda_lora`, `mtp_use_kda`, `num_kv_heads_for_linear_attn`, `qk_head_dim`); each is now held to the value the release writes, and refused by name at another.
- `glyd fit`, `glyd run` and `glyd serve` refuse LongCat-Flash-Lite-Sparse in words that name its indexer and what is missing (a layer kind for the indexer's choice of keys, and a reader that computes it). Before, they said only that the engine has no description of its architecture.
- The guide's Connecting tools page has setup notes for Claude Code, Continue (its editor extension and its command line `cn`) and Hermes Agent, and the table a server takes from OpenAI's reasoning efforts to a model's own (Qwen4's template refuses `none`, `minimal` and `medium`). `tests/clients/agents_check.sh URL` runs the three agents, each in a throwaway environment, through a task of tool calls against a server, and `tests/clients/openwebui_check.py URL --tools` has Open WebUI's own tool called through each of its connections. All of them, and the other client checks, ran against Qwen4-35B-A3B at wren on a 24 GB card.
- Nanbeige 4.3 runs: its release and its FP8 release (each product FP8 in blocks of 128, the embedding and the head in bf16) describe, and `glyd fit` plans them. Before, every command refused them on two keys of training's dropout (`embd_pdrop`, `resid_pdrop`), which no reader of the family uses.
- Nanbeige 4.2's FP8 release (`Nanbeige/Nanbeige4.2-3B-FP8`) is refused for its stored form (FP8 with a scale a channel under compressed-tensors, which the engine does not read) in words that name it. Before, it was refused on 17 keys its config writes for parts of the model's class that the release turns off (n-gram embeddings, hyper-connections, depth attention, the queries' and keys' norms); those are now read as off, and each one turned on is refused by name.
- Nanbeige 4.3's INT8 release (SGLang's `w8a8_int8`) and its DFlash draft model (`Nanbeige4.3-3B-Dflash2`, which drafts beside the model it drafts for and holds no embedding or head) are refused in words that say what each is.
- `glyd-engine usercheck --ref` (development builds) holds a model whose latent attention has an indexer of its own on the engine's own indexers' picks, as it already did on its routers' experts: each row's history now keeps the latent attention indexer's picks of rows served at once, the CPU reference takes them, and a pick apart from the reference's own fails where the reference's choice is better by 1e-2 or more on the engine's own scores of the pools. On an L4 at 4 users, the GLM family's random models (GLM-5.3-Flash's, GLM-5.3's in bf16 and FP8, the looped GLM layout) and the Kimi-K3 family's sparse-attention one, which failed with a worst row of 3.1e-4 to 7.7e-3 in KL, pass with 3.8e-6 to 3.3e-5; dots3.note's worst row went from 2.5e-4 to 2.1e-6. Before, the reference made its own picks, so a pick taken the other way at a near tie moved a row past the bound. `--floor` now names the first choice the two runs make apart in each sequence that parts, with how near a tie it is on each run's own input.
- A reply to a request with tools ends where the model starts writing a tool's answer or the list of tools itself (`<tool_response>`, `<tools>`, `<tool_result>`: the marks its own chat template writes around them). The calls before it are read; nothing after it is sent or read as a call. Before, a call the model wrote after a made-up answer was read as one of the reply's, and a made-up answer with no call before it was sent as the reply's text. A thinking that names the mark goes on, and a request with no tools is answered as before.
- `glyd-engine quality --table` writes a Markdown table that renders: its line of alignments under the header had one cell more than the columns, so
  GitHub and other Markdown readers showed the table as plain text. Seen on the first cards of a released model (Granite 4.2 3B on an L4, #842).
- Intern-S2-Mobius runs where its GPU does not hold its experts: each bank of experts that several layers read goes to the expert cache once, as one layer of it, and every layer that reads the bank goes through its places. On an RTX 4080 SUPER, where every level was refused, `glyd fit` now plans penguin with 43.2 GiB of experts in the computer's memory (368 places a bank on the GPU), and kestrel, linnet and wren the same way.
- `glyd fit --json`'s `load.locked_bytes` is what `--load-mode lock` locks and nothing else, as `/v1/glyd/info`'s `load.locked_bytes` is; the memory the driver pins (the experts and dense layers kept in the computer's memory, in every mode) is `load.pinned_bytes` in both. Before, `fit --json` counted the pinned bytes as locked too, so one name meant two numbers (22.2 GiB in `fit`, 0 in `/v1/glyd/info`, on a mixture with its experts on the host). `fit`'s line says the three apart (`N pinned by the driver, M locked by the load mode, K left in the page cache`), and docs/serve-api.md describes the two.
- `glyd fit`, `run` and `serve` take `inclusionAI/Ling-3.2-air` again. Its repository's config.json gained a top-level `rope_scaling` (YaRN, factor 4, for 1M context) on 2026-12-07, and every command refused the release with "rope_scaling not understood". The text model does not read that key (its rotary is built from its own config, which says none), so the release runs as it did: the same plan on every machine, the plain rotary, and 262,144 tokens of context, the text model's own: `--context 500000` is refused ("takes at most 262144 tokens of context"), as it is for the first header. A `rope_scaling` of another form there, and one in the text model's own config, are still refused by name.
- The installer (`install.sh`) says first, in one line, the GPU it found (its name, driver and compute capability, from `nvidia-smi`) and what it installs for it; with no NVIDIA GPU, or one older than Ampere, that line says what to do. `--engine=gpu|cpu|none` (or `GLYD_ENGINE`) chooses instead: the engine for an NVIDIA GPU even where none answers yet, the engine for the CPU backend, or the compression program alone.
- The guide has a page "Day-0 support": how many of each quarter's new releases ran on the night they appeared on the Hugging Face Hub, by their own builder or read generically, and how many were refused or gated. The nightly check of new releases now keeps each release's first-night outcome in a record, the file `day0.tsv` of the repository's branch `day0`, which the page's table is made from.
- Rerankers are served: `glyd serve` of a sentence-transformers CrossEncoder release (a pooling and a Dense score head, its query and document laid out by its chat template, as Nemotron 3.5 Rerank is released) answers reranking in Jina's and Cohere's form and in TEI's (`/v1/rerank`, `/rerank`, `/v2/rerank`, `/reranking`), vLLM's `/score` and the `/classify` of vLLM and SGLang. An embedding model answers reranking and `/score` with the cosine of its vectors. Ministral 3 is read inside Mistral 3's wrapper where it reads both ways, its vision tower left unread; sentence-transformers' Dense modules after the pooling are read for embedding models too.
- The guide's page "What fits on a machine" offers every release of the model catalog of the last six months: GLM-5.3-Flash, Qwen3.8-Flash-Next and Muse-Spark-Open are there now.
- `glyd help COMMAND`, `glyd man`, `glyd config show`, docs/config.md and docs/config.schema.json list the flags in the order of their names, and the man page lists a command's shared flags one to a line. Every flag is read as before.
- `glyd update` no longer stops with "the new glyd does not start on this computer" or "another glyd update is downloading" when the system holds the new program's file or the staging folder's lock for a moment longer; it tries again for up to a second.
- `/v1/glyd/info`: docs/serve-api.md lists every field of the answer with the `info_version` it came in (The fields and their versions). `info_version` is 21 now, as before, and from here it goes up by one for each field the answer gains; a field added after 21 has no number of its own, so a client tells it by its key. A client that checks `info_version >= N` for a field of version N (up to 21) reads the same as before.
- A request sent back for room is swapped into the same host store as the KV host tier's blocks, within one limit: its pages no longer sit in a separate pinned area, the tier's blocks give way to it when that limit is reached, and memory no swapped request holds goes back to the computer before a tier block is dropped. `/stats` `kv_host` now has `images` and `image_bytes`.
- Inkling 2 Mini's release (`thinkingmachines/Inkling-2-Mini`) is decoded at load: its experts as the release stores them, NVFP4 stacks whose scales are times each expert's amax over the stack's denominator (layers 0 to 19) and MXFP8 stacks (layers 20 to 23), are made bf16 stacks of the release's shape an expert at a time, and `run` and `serve` read that copy as lossy as the release. Before, the release was refused as a stored form no reader takes. The copy takes about 53 GB: no card here holds it, and it was not run on a GPU.
- compressed-tensors checkpoints in their other forms run as released: FP8 (a scale a tensor, a channel, a group or a block), MXFP8, NVFP4, MXFP4 and 8-bit integers, alone or several in one checkpoint, are decoded at load and held as bf16, as the packed-integer form already was, and said to be as lossy as the checkpoint. A checkpoint whose activations are quantized too (W8A8, W4A4) runs with its weights decoded and its activations in bf16, where before it was refused.
- `glyd pull` of a quantized repo (AWQ, GPTQ, bitsandbytes, ModelOpt NVFP4, compressed-tensors, MLX) downloads it and decodes it into the cache at once, after checking that the engine runs the model; before, `pull` refused such a repo as "already quantized in a stored form Glyd does not decode".
- `glyd update` downloads into a staging folder beside the install, and a download that is cut off goes on from where it stopped the next time.
  Each file is checked there before anything changes, and the new build is put in place one file at a time so that `glyd` runs at every moment; a
  swap that is cut off is finished by the next `glyd update`. The build it replaced is kept: `glyd update OLD` puts it back with no download.
- `glyd update --download` downloads and checks a release and stops there; `glyd update` then puts it in place with no download, offline too.
  `glyd update --check` and `glyd ps` say when a release is staged. Where `glyd run` or `glyd serve` finds a newer release (at most once a day), they
  start that download in the background for an install of install.sh's or install.ps1's; `GLYD_NO_UPDATE_DOWNLOAD=1` stops the download alone.
- After an update the background service is restarted on the new build on macOS (launchd) and Windows (the scheduled task) as on Linux, once it
  answers no request (ten minutes at the most; still busy then, it is left on the old build and the command that restarts it is said).
- `install.sh --uninstall` and `install.ps1 -Uninstall` also take out the build an update kept and its staging folder.
- A dense model now has the hummingbird level, taken only when you name it: `glyd run MODEL:hummingbird` (and `serve`) keeps every attention and MLP matrix at 2 or 3 bits on the GPU, the embedding and head at kestrel, so a dense model larger than the card runs from the GPU instead of with layers in the computer's memory. The planner never chooses it and never steps down to it: a run that names no level stays at wren with layers in RAM. Its first run makes the directory once from the release (a pass over a built-in text to weigh each matrix, then the pack); `glyd fit MODEL:hummingbird` says what that takes. For the dense families of the described layers (Granite among them). Its quality on Granite 4.2 30B: KL 0.64 from wren over 192 prompts (wren's most likely token at 64.6% of them), reasoning tasks 10 of 10 as wren, code tasks 4 of 10 where wren has 7.
- `glyd serve` gives the KV cache's GPU memory back while another program wants it: where another program leaves less than 512 MiB of the GPU free, or a step finds no memory, the cache is made again at half its size (down to a sixteenth, never less than one request's context), the requests that run are sent back and go on from their tokens, and the cache is made whole again once the program has given its memory back. `memory.pressure` in `/v1/glyd/info` (`info_version` 21) and `glyd ps` say what the cache gave back.
- `glyd service` knows a model's GPU memory before its first load, from the plan `glyd fit` makes for it, and unloads the least recently used idle models before the load instead of after a failed one; after an unload it waits (10 seconds at most) until the driver says the memory is free; a model's memory is measured again once its first request is done.
- `glyd service` tries a load that failed for want of GPU memory again at half the context, down to 4,096 tokens; `glyd ps` says `context reduced from 32768 to 16384 tokens` and the status JSON has `context_reduced`.
- bitsandbytes checkpoints run as released: a model saved with `load_in_4bit` (NF4 or FP4, with or without double quantization, as unsloth's `-bnb-4bit` repos are) or `load_in_8bit` is decoded at load, each weight its code's value times its block's maximum (8-bit: its row's scale over 127), and held as bf16, as AWQ, GPTQ and MLX checkpoints are. `fit`, `run`, `serve`, `ls` and `/v1/glyd/info` say the model is as lossy as the checkpoint. `fit` of a repo that is not downloaded reads each matrix's shape from its small quant_state by a range request; nothing of the weights is downloaded. 4-bit codes stored in another type than bytes are refused by name.
- With Kimi-K3's or DeepSeek-V4's experts partly in the computer's memory, the experts the computer works out are added up in the GPU's own order and with its tensor cores' arithmetic, so each is the GPU's result to the bit: a reply is the same from one run to the next, and the same as with every expert on the GPU, whichever experts the computer took. This holds beside a GPU whose tensor cores add as an A10's and an L4's do (compute capability 8.6 and 8.9, the RTX 30 and 40 series among them), which the engine checks at load with a short probe of the card; beside any other it keeps its earlier order and says so in one line. The computer's share of the experts is 17 to 23 times slower this way (a Kimi-K3 expert on 8 threads: 3.1 ms before, 70.7 ms now), so the automatic mode gives it fewer.
- AliceAI's GGUF files (`alice_ai`, such as robolamp's BF16 and quantized files) are read: the file's metadata becomes the release's config and its tensors the release's (the norms the converter stores as 1 + w read back). Before, they were refused. Files written under the name `aliceai`, another converter's form without the depth mix's norm weights, stay refused, now saying why.
- The guide's GGUF section lists every family with what of its GGUF files loads: the architecture names read, those refused by name, and the families with no GGUF form mapped. The refusals of Ergo's, A.X-K2's, ERNIE 5.5's and AliceAI's GGUF files now say what is missing and what the files on the Hub hold (for some, only types the engine does not decode, such as MXFP4 and the IQ types), and AliceAI's files written under the name `aliceai` are refused naming the family, where they were refused as of no family.
- The chat templates of Ling 3, Flint, Beam, Domyn Edge, AliceAI, Muse Glimmer, Cosmos3 and Alpamayo 2 (one template), Step and Mellum 2, each from the family's newest release, are held by tests: on conversations with tools, two calls and their answers, a system message, several turns with thinking and one message, with and without the generation prompt and with thinking off, the prompt the engine writes is the one transformers writes, byte for byte (135 prompts), and each family's tool calls and thinking are read back from the template's own text. The guide's table of tool-call rows (docs/tool-call-rows.md) lists these families. AliceAI's calls (`[TOOL_CALL_START]NAME` and the arguments' JSON, in the template its base release ships for fine-tuning) are read by no row yet: a request with tools is refused for that template, in words. Granite Swash and Unlimited OCR releases ship no chat template.
- Inkling 2's GGUF files are read (`inkling2`, and `inkling2_loop` for Inkling 2 Mini, such as ggml-org's and unsloth's): the file's metadata becomes the release's config and its tensors the release's, what llama.cpp's converter changed undone (each depth-mix query moved back to its own block, the full layers' short-convolution taps and the relative-position table turned back, each expert's gate and up rows interleaved again, the looped layers' cross-pass queries gathered back into the release's two tensors). Before, they were refused. The file's experts are the floats the converter decoded from the release's FP8 and FP4 (in a BF16 file each rounded to bf16), so the model runs as a bf16 copy of the release does; its draft layers and vision tower are not in the file.
- A model's license is said as the Hugging Face Hub states it, in one line with the model card's link (`License: apache-2.0. Model card: https://huggingface.co/ORG/NAME`): by `glyd pull`, and by the `glyd run` or `glyd serve` that first downloads a model. Where the Hub states none, the line says `no license stated on the Hub`; no name is put in its place. `glyd ls --license` adds a LICENSE column read from each downloaded model card, and `glyd ls --json` has each model's `license`.
- A gated model your token cannot reach is refused before anything is downloaded, saying it is gated and how to get access: accept its terms on its page on the Hub, then run `glyd login`. Before, it was refused as a name that was wrong or a gated or private model, without telling which. Glyd adds no step of its own to accept: a model your token may download is a model Glyd runs.
- A model's LICENSE, use policy and NOTICE files and its model card are downloaded with it, and its license files are kept in every directory Glyd makes of it (a packed copy, a copy decoded from a GGUF file or quantized weights, its saved experts, its hummingbird directory); `glyd rm` takes them out with it. A copy made by an earlier glyd is given them the next time it is used, once `glyd pull` has fetched them.
- `glyd service`: a pull over HTTP says the model's license in a line of its own and in its size line (`glyd.license`, with the Hub's `gated`) and its `pulling` and `pulled` events; a gated model the service's token cannot reach is refused 403 with how to get access; `/v1/models` and `/api/tags` give each downloaded model's `license`.
- MLX checkpoints run as released: a model given as an mlx-lm repo or directory whose `config.json` has MLX's `quantization` block (affine mode, 1 to 6 or 8 bits, groups of 32, 64 or 128, a module's own bits where the block names them) is decoded at load, each weight `scale * code + bias` of its group, and held as bf16, as AWQ, GPTQ and GGUF files are. `fit`, `run` and `serve` say the model is as lossy as the checkpoint. MLX's other modes (mxfp4, mxfp8, nvfp4), experts stacked as mlx-lm's switch layers and mlx-vlm's names are refused by name.
- The chat page of `glyd run` and `glyd serve` draws tables, quotes, highlighted code and Mermaid flowcharts, and a finished HTML or SVG block
  has Preview: the page runs in a frame sandboxed to its scripts alone, with no network and no reach into the chat; a script error is said under
  it with Ask to fix. Its Stats show the writing speed, the GPU's load, memory, temperature and power, the CPU, the RAM and the disk live, and
  each answer says how long its first words took and its tokens a second. As Ibis's page had them; the look is unchanged.
- `GET /v1/glyd/status` answers on every server (it was 404 without `--page`), with the requests running and waiting and the tokens written a
  second; the computer's numbers are sampled only while a page reads them.
- `glyd run` and `glyd serve` name a model given as a GGUF repo's file or a quantized checkpoint as it was given in every line they print (`Ready in 2s: ORG/NAME-GGUF:Q4_K_M on ...`), and the line that says which lossy level a run takes tells you to hold it as `ORG/NAME-GGUF:Q4_K_M:kestrel`, a name `glyd run` takes. Before, these lines named the folder of the cache that stands for the model, a path under your home folder. The lines that say a model is being decoded or packed, the drafting line, a LoRA adapter's line and `glyd service`'s start line write a folder under your home folder with `~` for it.
- The CPU backend's plan line says a quantized GGUF file's or checkpoint's weights are as lossy as the file (`Plan: penguin on the CPU, the quantized GGUF file's weights (Q4_K) decoded, as lossy as the file: ...`). Before, it said `penguin (lossless)` of them.
- `glyd doctor` on a Mac says that models run on the CPU backend and the Apple GPU's backend (Metal) is planned, as a note with nothing to install. Before, its GPU line told you to install an NVIDIA driver.
- In the `ghcr.io/surya-koritala/glyd:cpu` image, `glyd run` and `glyd doctor` name the engine's image both ways: without `--gpus` it runs models on the CPU backend, with `--gpus all` on an NVIDIA GPU. Before, only `--gpus all` was named.
- A refusal that a model does not fit says `the GPU here has 15.2 GiB free` of one GPU (`the 8 GPUs here have ...` of several). Before: `the 1 GPU here have`.
- `glyd fit --machine 8xh100` (and a run on several equal GPUs) puts a model one GPU holds on GPU 0 at every level. Before, its lossless level was planned on GPU 7 and its lossy levels on GPU 0.
- A reply's `model` names the LoRA adapter the request ran with on Anthropic's Messages API, the Responses API and Ollama's `/api/chat` and `/api/generate`, as chat and completions already did. Before, those three named the base model though the adapter ran.
- On a Mac, the installer says it installs glyd with Glyd's engine linked in (it runs models on the CPU backend). Before, it said it installed the compression program.
- `glyd ls` says a model is lossy where its weights are a quantized file's or checkpoint's, as `fit`, `run`, `serve` and `/v1/glyd/info` do: a repo of quantized GGUF files lists `gguf q4_k_m,q8_0, lossy` (it listed the quantizations alone; 16-bit files stay `gguf bf16`), and a quantized checkpoint lists its form, `GPTQ INT4, lossy` (AWQ, GPTQ, ModelOpt NVFP4, compressed-tensors' integer packs), where it listed `penguin`.
- Muse Spark (`meta-models/Muse-Spark-Open-816B-A42B`) reads images. Its vision tower is described and run: a learned table resampled to the image's grid, 50 layers turned by a 2-D rotary, most of them over windows of 32 x 32 patches and every fourth over the whole image, and an adapter into the text model's width. An image is resized as the release's processor resizes it (Lanczos, up to 4,096 tokens) and its tokens are put between `<|image_start|>` and `<|image_end|>`. Images are read through the OpenAI, Anthropic and Ollama APIs of `serve`, and `towercheck` holds the tower stage by stage against its CPU reference. The release itself needs more memory than one GPU has; the tower was checked on its own release weights on an L4. Before, an image prompt to Muse Spark was refused.
- A level's save of Muse Spark keeps its vision tower's tensors.
- Muse Spark's audio tower is described and runs on the GPU: a causal convolutional pyramid over the raw 24 kHz waveform, one row of the text's width every 1,920 samples (80 ms). `towercheck MODEL CLIP.wav` holds it step by step against its CPU reference. On an L4 the release's own audio tower passes on two clips, and its rows are within cosine 0.99995 of the same tower built from transformers' modules. No API reads audio yet: a request with audio is refused as before.
- Muse Spark's NVFP4 release (`meta-models/Muse-Spark-Open-816B-A42B-NVFP4`) is read: `glyd run` and `serve` decode it to a bf16 copy first, as they do other quantized checkpoints. Its routed experts are stored as ModelOpt's stacks of NVFP4 (a layer's experts one tensor beside its scales); each stack is decoded an expert at a time, the gate's rows and the up's each by their own global scale. The copy is the bf16 release's tensors, name for name and shape for shape, and as lossy as the NVFP4 checkpoint. Before, a Muse Spark checkpoint with a `quantization_config` was refused. No release of this family fits one GPU here: the decoding was checked on the release's recorded header and on small stacks, and no NVFP4 Muse Spark was loaded.
- A flag of another command is refused, with the commands that take it, before anything is downloaded or started: `glyd fit MODEL --port 8000`, `glyd run MODEL --users 4`, `glyd pull MODEL --context 4096` and `glyd ls --lora a=b` now exit 1 with `glyd fit: --port is not a flag of this command (...). Those that take it: ...`. Before, only `--json` and `--machine` were refused and every other flag was taken and did nothing. The program's name is said once (it was `glyd: glyd run: ...`).
- `glyd help COMMAND` and the man page list every flag a command takes, its own ones too (`run --prompt`, `--max-tokens`, `--image`; `doctor --bundle`, `--report`; `costs --predict`; `bench --suite`, ...). `glyd run` and `glyd preflight` no longer list `--users`, which neither reads (a run answers one prompt at a time); `glyd run` lists the sampling defaults, the chat template, `--no-think` and `--reasoning-budget`, which it reads; `glyd connect` lists `--host` and `--port`.
- `glyd bench --context N` reaches the server the bench starts (only `--ctx` did); `--layout` and `--chunk`, which that server never read, are refused.

## v0.39.0 — 2026-12-09

- `glyd rm REPO` takes out what Glyd made for a model (its packed copies, the copies decoded from its GGUF files or quantized weights, its saved experts and hummingbird directory) whether or not the model's files are still in the Hub's cache; before, once another install or `huggingface-cli delete-cache` had taken the Hub files out, it said the model was not downloaded and left the rest (23 GB in one audit). A decoded GGUF copy now records its repo; one made by an earlier glyd is found by the Hub's list of the repo's files, or taken out by the name `glyd ls` shows (`glyd rm gguf/STEM-KEY`). `glyd rm REPO:Q4_K_M` takes out one of a GGUF repo's files and its copies. Each line says what was removed and its size.
- `glyd ls` lists what is left of models that are not downloaded under the name `glyd rm` takes, with each directory and its size (`left` in `--json`), where it gave one total; and lists LoRA adapters apart with their base model, not as models at the penguin level.
- GGUF files of Qwen 4 (`qwen4exp`: Qwen3.8-Flash-Next and Qwen4) are read: the file's metadata becomes the release's config (Qwen4's class where the file's tokenizer is named `qwen4`), and its tensors the release's: the n-gram table split back into its 128 shards, its hash constants written from the metadata as the release's int64 tensors, the indexer's query and key products and the experts' gate and up products joined back, each residual's mixing and injection split apart, the norms stored as 1 + w undone. The headers of unsloth's BF16 files of both describe as their releases do, tensor for tensor at the release's shapes; on the real Qwen4 file, 23 range-read checks against the release's safetensors are equal (A_log within 5.3e-8). The file's draft layer is not run, and a file whose n-gram table is IQ4_NL (ggml-org's quantized Qwen4 files) is refused by the type, as other IQ types are.
- A Qwen4 GGUF's tokenizer (`tokenizer.ggml.pre` `qwen4`) is read, and without the NFC normalization of Qwen3.5's: its own tokenizer has none (before, the name was refused). The Hy4 preview's GGUF tokenizer (`hyv4`) is read as Hy4's.
- The GGUF forms of Inkling 2, Hy4 and MiniCPM5's mixture of experts (`minicpm5_moe`, before an architecture of no family) are refused naming the family and what is missing.
- `glyd run Qwen/Qwen4-35B-A3B:hummingbird` and `glyd serve ...:hummingbird` make the hummingbird directory themselves the first time, with no other command: they count each expert's use over 32,768 tokens with the release at the first block level that loads here (kestrel on a 16 GB card, the experts the card has no room for copied in), pack the directory into the engine's cache, say each step as it goes, then load it; later starts load it at once. On an RTX 4080 SUPER the first start made it in 6 min 5 s and was ready in 6 min 46 s, the next in 34 s. `glyd fit MODEL:hummingbird` plans the level by the directory before it is made and says what the first run will do, about how long it takes and the disk it needs; a run with no level named never starts it of its own accord. `glyd prepare MODEL:hummingbird` makes it too.
- The Anthropic Messages API refuses an image block sent to a model that reads text only (400, `a content block of type "image": this model reads text only`), as the OpenAI, Responses and Ollama routes refuse an image. Before, the image was left out and the model answered about a picture it was never given.
- `glyd supports MODEL` says yes (exit 0) to a model no builder takes that the engine reads from its own files, as `fit` plans it and `run` runs it. Before, it refused such a model ("no description of it").
- A LoRA adapter given by its Hub id is found in the Hub's cache offline: `glyd service` starts a variant made with an `ADAPTER ORG/NAME` line whose adapter is downloaded, and `glyd serve MODEL --lora NAME=ORG/NAME` runs with `HF_HUB_OFFLINE=1`. Before, the Hub was asked offline and the adapter refused.
- `glyd serve --device cpu --lora NAME=PATH` (and a variant with an `ADAPTER` line served on the CPU backend) is refused in words: the CPU backend runs no LoRA adapter yet. Before, the adapter was left out and a request naming it ran the model without it.
- Inkling and Inkling 2 serve a required or a named tool call (`tool_choice` `"required"` or a function), where they were refused: the call's markup
  (`<|message_model|>NAME<|content_invoke_tool_json|>{"name":"NAME","args":{...}}<|end_message|>`) is derived from the model's chat template, the prompt
  opens the call, and at the default strict level its grammar holds the call, as for the other families; a call the model makes of its own accord is
  held from its `<|content_invoke_tool_json|>` mark.
- The tool-call row of Qwen3, Qwen3.5 to Qwen4, Nemotron 3, LFM3-VL, MiniCPM-V, GLM-5.3 and DeepSeek-V4 and V4.1 is now the one derived from the
  model's chat template, mark for mark the row written for them before: `/v1/glyd/info` says `tool_calls.reader` `"derived"` and `row` `"derived"`
  for them (it said `hermes`, `xml`, `glm` or `dsml`). Their calls are read as before.
- Ergo's forced call opens its JSON as its template writes it, with no space after a colon or a comma.
- Qwen4's kestrel, linnet and wren levels pack the release's experts once into the engine's cache and read them from there at every later start. On an RTX 4080 SUPER (16 GB) the first start at kestrel packed them (26.2 GB in 51 s) and was ready in 1 min 30 s; the second was ready in 41 s, where every start took 69 to 86 s before. Where the disk has no room for them the level packs them as it loads, as before, and says so. `glyd rm Qwen/Qwen4-35B-A3B` removes the copy.
- `fit` says the hummingbird level's experts are at 2 to 3 bits (it said 2 to 4; every expert is coded at 2 or 3), and counts a hummingbird directory's routed experts among its parameters: Qwen4's directory reads 56.4B parameters and its plan 5.5 bits a weight, where it said 24.2B and 21.7. The bits a weight of a plan leave out the n-gram tables read by rows from the checkpoint's files, which every level holds as stored.
- `glyd service` stops a pull whose client leaves, as Ollama does: `ollama pull` stopped with Ctrl-C, or a program that closes the connection, whether the pull streams its progress or not. What was fetched stays, and the next pull of the model goes on from there; the status events say `pull_cancelled`. Before, the download ran to its end with no one waiting for it.
- `glyd service` no longer keeps a hold on the GPU after a pull. The first line of a pull (what `glyd fit` says of the model here) looked at the GPUs from the service's own process and kept a context on each (186 MiB of an L4), so a model unloaded after a pull left that much of the GPU taken until the service stopped. On an L4 with Granite 4.2 3B: 15,628 MiB while loaded, 3 MiB after `ollama stop` (192 MiB before this change).
- `tests/clients/ollama_manage_check.py` runs Ollama's Python client through `glyd service`: a pull left part way, the pull again with a progress bar, a chat, `ollama stop`'s unload with the GPU's memory given back, and the delete.
- A release is one run of one workflow, from the tag to the install check: it builds every file, checks all 29 (names, sha256, signatures as the installers check them) before it attaches them, and publishes the release page only once every file is there. PyPI, the Docker images and the formula and winget manifests follow from those files; the installers, `glyd update` and the Docker images check the same signers as before.
- Qwen4 runs at the hummingbird level. `glyd-engine calibrate-experts Qwen/Qwen4-35B-A3B usage.json --level wren` counts each expert's use with the model at wren (`--places N` on a card that does not hold its experts: the rest copied in from the computer's memory), `glyd-engine pack Qwen/Qwen4-35B-A3B DIR --layout hummingbird --usage usage.json` writes the directory once, with no Python, and `glyd run DIR` and `glyd serve DIR` load it by plan: the routed experts at 3 and 2 bits by use, everything else the release's weights exactly. On an RTX 4080 SUPER (16 GB) the 57 GB directory was ready to serve in 23 to 25 s, with 146 of each layer's 256 experts on the card and all of them in the computer's memory, where each start at kestrel or wren packs the release's experts again (69 to 86 s). The counting ran on a 24 GB card at wren; the pack took 201 s. A hummingbird directory asked at kestrel, linnet or wren is refused in words.
- A hummingbird directory records each layer's experts by its decoder layer, so a model whose layers have more than two parts (Qwen4's n-gram embedding) packs and loads; directories packed before read as they did. The pack copies the release's folders of other files too (Qwen4's chat template in `tokenizer-compat/`).
- North (`CohereLabs/North-Micro-Vision-Instruct`) reads images. Its vision tower is the Qwen-VL tower with three deepstack mergers, whose rows are added to the text model's residual at the image's tokens after its first three layers; the image's tokens turn by M-RoPE positions of the image's rows and columns. Images are read through the OpenAI, Anthropic and Ollama APIs of `serve`, and `towercheck` holds the tower stage by stage against its CPU reference. Before, an image prompt to North was refused.
- A level's save of a model whose tower is the Qwen-VL kind keeps the tower's tensors, so images are read at kestrel, linnet and wren too.

## v0.38.2 — 2026-12-08

- MiniCPM5 serves tool calls: a request with tools was refused; its calls (`<function name="NAME"><param name="KEY">VALUE</param></function>`, a text with a new line, a `<` or a `&` between `<![CDATA[` and `]]>`) are read whole and streamed, and a required or named call is held to the tool's schema, by a row derived from its own chat template with no row written for it.
- A tool call's list or object argument written as a Python literal (`['Bern', 'Basel']`, `{'pace': 'slow'}`), as a template that prints values as Jinja does writes it, is read as JSON where the tool's schema says it is not text.
- `docs/tool-call-rows.md` lists every family's row (its calls' and thinking's marks, and whether its template derives it), made from the rows by a test.
- GGUF files of Aion and Dory run: their metadata becomes the release's config and their tensors the release's (Aion 1.0 Instruct's BF16 file and Dory 1.0's own Q5_K_M file read whole). A Dory GGUF runs its recurrent loops as many times as the file says, as llama.cpp does: NVIDIA's own file says 4, where the release's config says 2. GGUF files with the `tekken` or `pixtral` pre-tokenizer are read.
- A GGUF whose control tokens come first in its vocabulary (Dory's, Mellum's) keeps their ids: its chat template's marks (`<|im_start|>`, `<|im_end|>`) were read as other tokens, so every chat prompt from such a file was wrong; completions were not affected.
- A GGUF of Inkling 2, Hy4, Ergo, A.X-K2, ERNIE 5.5 or AliceAI is refused naming its family and saying its GGUF form is not read yet, where it was refused as an architecture of no family; a Qwen4 GGUF's refusal names Qwen4.
- A flag that only other commands take is refused again, with exit 1 and the commands that take it: `glyd run MODEL --json` and `glyd ls --machine h100` say so and start nothing. Since the check for flags that nothing reads came in, they ran as if the flag were not there.
- The examples in the README, the guide, the service and config pages and `glyd help run` use Granite 4.2 3B (`granite4.2:3b`), the model the install script's next step names, in place of Gemma 4 12B; the `fit`, `doctor` and `config show` output they print is the program's own for it.
- MiniCPM5's answer is `content`: its `</think>` closes the thinking. A special token that is only a part of a longer mark (its `/think`, inside `</think>`) is no longer read as a mark of its own; before, the whole reply, the answer with it, was `reasoning_content` and `content` was empty.
- `glyd fit MODEL --context N` where no level holds that context plans the longest shorter context that loads, as `run` and `serve` load it, and exits 0; before, it said "Plan: none fits" and exited 3 beside a ladder that said the model loads.
- `glyd serve` of a GGUF repo's file (`REPO-GGUF:Q4_K_M`) or a quantized checkpoint (`ORG/NAME-GPTQ`) names the model as it was given in every answer's `model`, `/v1/models`, `/v1/glyd/info` (`model.id`, `model.source.repo`) and the start line; before, each said the folder of the cache it reads, a path under the home directory. Ollama's names for it are unchanged.
- `glyd pack` where glyd-gpu is not installed (every release install) says that the release does not include glyd-gpu, how to install it, and that `glyd prepare MODEL` packs a model for this GPU; it said glyd-gpu ships beside glyd. `glyd help compress` and `glyd help decompress` print the codec's options; they answered "is not a command of glyd".
- The six-month window of recent models moves with the date: a family whose default model was released more than six months before today is listed as older from that day (`glyd names`, `glyd ls --all`, the names a refusal offers), where the cutoff was fixed at 2026-05-20. Gemma 4 (2026-05-23) is now an older family; its names still resolve.
- Granite 4.2 (3B, 8B, 30B; released 2026-08-07) has short names, `granite4.2:3b` and the rest. A new install's next step (install.sh, install.ps1), `glyd doctor`'s sample plan and the guide's first run name Granite 4.2 3B in place of Gemma 4 12B.
- A command whose output cannot be written (a full disk, a file that refuses writes) says so in one line, `glyd: the output could not be written: No space left on device (os error 28)`, and ends with status 1. `glyd ls`, `glyd help`, `glyd fit` and the rest panicked (status 101), `glyd run` wrote a crash record for it, and `glyd run`'s answer was lost with status 0. A closed pipe (`glyd ls | head -1`) ends quietly.
- A forced tool call no longer prints llguidance's "can't backtrack ... this may confuse the model" on the server's standard error at each call: a text value's closing mark is now part of its value's lexeme, not a hidden stop the engine was asked to take back. The arguments were and are the model's own text.
- `glyd ls` counts a model's files in the Hugging Face cache's shared blob store (`hub/blobs/`, where a recent `huggingface_hub` keeps them), and `glyd rm` takes them out where no other repo links to them, saying what it left; before, `ls` showed 0.1 MiB for a 2.2 GB model and `rm` left its weights.
- `glyd ps` and `/v1/glyd/info`'s `memory.pressure` see GPU memory another program takes while the model is idle: the server reads it once a second with no request running too (before, nothing was read until the next request).
- `glyd rm` of a GGUF repo or a quantized checkpoint takes out the 16-bit copies decoded from it (`gguf/`, `quantized/` in Glyd's cache) and their packed copies, which it left before (19.7 GB after two small repos in one test); `glyd rm FILE.gguf` takes out the copies of a file of your own (the file stays), and `glyd ls` lists each copy under its repo with its size, and totals those no downloaded model claims.
- On a Mac, `brew install glyd` installs the release's Mac tarball, whose `glyd` has had the engine linked since 0.38.0: it runs models on the CPU backend and `glyd doctor` says so (0.38.0's changelog said Homebrew's `glyd` stays the compression program; on Linux it does). The install check now expects that.

## v0.38.1 — 2026-12-08

- Every layer across GPUs no longer needs the GPUs to reach each other directly: GPUs with no peer access (many GeForce cards) gather each product's slices through pinned memory of the computer that every GPU maps, with the same kernels; the planner still cuts such a machine's model into stages unless a development build asks (`GLYD_TP=1`). The plain dense kind, the described layers, Hunyuan's layout and Inkling 2's slice their matrices across a group of GPUs too; the GPU job holds Kimi-K3, GLM-5.3-Flash, DeepSeek-V4, the described layers, Hunyuan and Inkling 2 on one GPU (two places of the group, both gather paths), every logit the one-GPU run's to the bit. None of this has run on several GPUs yet.
- `install.ps1` runs again on Windows: 0.38.0's did not parse (a variable followed by a colon in one message of `-Uninstall`), so it stopped before installing
  anything, and 0.38.0 has no Windows zip. The release's Windows check now parses the script with PowerShell's own parser and runs `install.ps1 -Uninstall`
  after the install.

## v0.38.0 — 2026-12-08

- The engine can be embedded (#249): a Rust API (`glyd_engine::library`) and a C library over it (`glyd-engine-c`, `libglydengine`, its header
  `include/glyd_engine.h`). A program opens a model as `glyd serve` loads it (by directory, Hub name, short name or GGUF file, with a level, a context
  and a GPU), generates from a text, token ids or a conversation with a callback for each token, tokenizes, detokenizes and closes it.
  - A load callback is told the stages and their bytes (files, weights on the GPU, ready) and can stop the load: what it had allocated is freed.
    A generation callback is told the prompt as it is read, then each token with its text, and can stop the reply.
  - The C interface: opaque handles, status codes with the last error in words, no panic across the boundary, UTF-8 strings with stated
    lifetimes, a version and an interface number; a test holds the header to the library's exports. docs/library.md says how to build and link
    it, and the rules for threads and errors.
- `glyd serve` holds its queue's bounds exactly: the scheduler, which owns the queue, refuses a request that would pass `--max-queued-requests` or `--max-queued-tokens` once its prompt is counted, so requests that come together can no longer pass a bound by a few. Two new bounds: `--first-token-target SECS` caps the waiting prompt tokens at what this model's prompts run in that time on this machine (the rate its plan's runs measured, then the server's own), and `--kv-free-floor X` refuses new requests while requests wait and less than that share of the KV cache is free. Every refusal of these bounds, and every request a waiting or running timeout ends, is now 503 with `Retry-After` in its API's error shape, answered at once. `glyd service` holds a request waiting for a free model place to `--waiting-timeout` where it is given (30 s otherwise), and its 503s carry `Retry-After` too.
- `--admission-order lpm|shortest-prefill-first` (SGLang's policies) lets in first, within a priority and over the first 64 waiting requests, the request whose prompt the KV cache holds most of, or the one with the fewest prompt tokens still to run; `--admission-aging SECS` (10 s) bounds how long the order may hold a request back. The default stays arrival order. `glyd_queue_uncached_prompt_tokens` and `/stats`' `queue_uncached_prompt_tokens` say how much waiting prompt work the cache does not already hold.
- With `--long-prefill-token-threshold`, two of vLLM's settings: `--long-prefill-token-threshold-adaptive` gives long prompts read together an equal share of each step, and `--max-long-partial-prefills N` limits how many long prompts are read in one step so short prompts go beside them. A short prompt's first token no longer waits for a long prompt to finish reading.
- Request priorities reach every API: the Messages API and Ollama's `/api/chat` and `/api/generate` take the same `priority` field as chat, completions and Responses. `--wait-cap SECS` lets a request that has waited that long in next, whatever its priority, so a low-priority request is not starved by a steady stream of high ones. `--priority-scheduling-preemption-threshold N` (SGLang's) sends a running request back for a waiting one more preferred by more than N; the one sent back goes on later with its stream whole. `--key-policy JSON` names API keys by their SHA-256 and gives each a weight and a priority range: the turns within a priority are shared among the keys by deficit round robin (two keys of equal weight, one flooding, each had half of the tokens let in). New metrics count sequences by priority and key, and the tokens each key used.
- `glyd fit` names a GGUF repo's file (`REPO-GGUF:Q4_K_M`) or a quantized checkpoint as you gave it, in its first line and in `--json`'s `model`; before, both named the folder in the cache it plans from, a path under your home directory.
- A release's config key that is null no longer refuses the model: gemma-4-31B-it, whose config carries `expert_intermediate_size: null`, was refused by `fit`, `run` and `serve` with "config key expert_intermediate_size is not understood".
- In the compression program's image (`ghcr.io/surya-koritala/glyd:cpu`), `glyd run`, `serve` and `doctor` say to use the engine's image (`ghcr.io/surya-koritala/glyd`), not the release script.
- `glyd service` answers `GET /api/version` itself, as `glyd serve` does: Ollama's clients ask it first (`ollama --version`, Open WebUI), and the service answered 404.
- A model cut into stages over GPUs serves several users at once: each stage holds every user's keys, values and states of its layers, the planner keeps `--users` where they fit beside the stages (it planned one sequence before), and each user's reply is the reply alone. A prompt's chunks, and a step's sequences, are queued through the stages, so the stages work at the same time on different chunks or sequences; a slow stage holds the ones before it back. The plain dense kind and the described layers load in stages too. All of it is held on one GPU (every stage on GPU 0, each its own thread), never run on several GPUs; how much faster the queue makes a prompt on two GPUs is not measured.
- `glyd-engine towercheck` holds a tower layer to twice the CPU reference's own rounding noise (its bf16 rounding points against f32, printed
  beside each layer) where that is larger than the layer kind's bound. MiniCPM-V 4.7's window merge, whose MLP sums four times as long as a plain
  layer's, is within it on the release; every plain layer keeps its bound.

- `glyd serve` of Qwen4 (`Qwen/Qwen4-35B-A3B`) at a lossy level starts: the plan counted the first block of the sparse attention's
  pooled keys (an entry every 4 tokens) at a token's bytes, and the server stopped after loading, its pools a block short of the context. On a
  16 GB card with the experts in the computer's memory it answered chats, tool calls and thinking requests at kestrel and wren (77.8 and 111.4
  tokens a second for one user).
- LoRA adapters: `glyd serve MODEL --lora NAME=PATH_OR_REPO` (once for each adapter) serves PEFT LoRA adapters beside the model, a directory of `adapter_config.json` and `adapter_model.safetensors` or its Hub id, and a request whose `model` is NAME runs with that adapter, as vLLM's `--lora-modules` do; `/v1/models` lists each adapter with the model as its `parent`, and `/v1/glyd/info` names them (`adapters`, `info_version` 19). An Ollama Modelfile's `ADAPTER` line is read too: `glyd serve VARIANT` runs every request with the variant's adapter. The adapter's update is added at each adapted product's output and never folded into the weights, so the model's own replies stay as they were, at every level, and requests of different adapters run in one batch, each with its own; the prefix cache is each adapter's own. DoRA, LoRA biases, modules saved whole, aLoRA, GGUF adapters, `--exact-replies` with adapters and a module the model computes where no adapter is taken are refused by name. Adapters are given as the server starts: none are loaded or unloaded while it runs yet.
- Models run where there is no GPU: on a Mac, or a computer without an NVIDIA GPU, `glyd run` and `glyd serve` load the model on the new CPU backend,
  and `--device cpu` asks for it beside a GPU (`--device gpu` refuses to fall back). It is the engine's reference arithmetic of the layer kinds,
  run whole: correct (its logits are that reference's, bit for bit, on every logits case's small model) and slow, with nothing tuned yet. On an
  Apple M1 Max, LFM3-1.7B (its Q4_K_M GGUF, held as bf16) loaded in 3 s and wrote about 8 tokens a second. It runs the lossless level alone (the
  release's weights as stored; a quantized GGUF file or checkpoint decoded as on a GPU), one request at a time, and reads no images yet; a lossy
  level is refused on it. `glyd fit` plans it in the computer's memory (the weights, the keys and values in f32, the server's own and the margin
  kept for the system) before anything is downloaded, at 8,192 tokens of context unless `--context` asks for another, and `glyd doctor` says
  "GPU none found: models run on the CPU backend here" where it used to fail.
- The Mac's release tarball holds `glyd` with the engine linked, so `glyd run`, `serve`, `fit` and `doctor` work on an Apple silicon Mac from a
  release file (the PyPI wheel and Homebrew's `glyd` stay the compression program). The release script says so on a Mac, and on Linux with no
  NVIDIA GPU `GLYD_CPU_ENGINE=1` installs the engine too.
- MiniCPM-V 4.7 reads images: an image is a thumbnail and up to nine slices, as the release's processor cuts it, through its SigLIP tower and window
  merge on the GPU, and its tokens take the release's canvas positions in the text. The image's pixels, tokens and positions are the release's own
  processor's and model class's; the tower is held to its CPU reference layer by layer. MiniCPM-V 4.6 and MiniCPM-OCR still read text alone.
- Qwen4 runs (`Qwen/Qwen4-35B-A3B`, `qwen4_moe`): the release of the Qwen 4 preview's layers (Gated DeltaNet, the sparse attention's indexer, four
  residual streams, the hashed n-gram embedding, 256 experts) at its own counts. Penguin needs about 63 GiB of GPU memory; on a 16 GB card
  `glyd fit` plans kestrel, the experts in the computer's memory (about 24 GiB) and a cache of them on the GPU, the n-gram table (39 GiB) read
  from the release's files where it lies. Its prompts are tokenized as the release's own tokenizer does it: each part of the conversation on its
  own, so that `<think>` written by a user stays text and the token ids are the release's (its README's example, id for id). Its FP8 release is
  refused by name: its n-gram table has one scale for the whole table, which no table reader takes yet.
- A model whose type no description builder takes is now read from its own files before it is refused: its `config.json` and the headers of its
  safetensors, by the structure of its tensors (a pre-norm decoder of attention with grouped heads, rotary positions, windows by layer type, and
  a gated MLP or experts with a router), each tensor accounted for by a layer kind the engine has. It runs in the row of the described layers,
  and `glyd fit`, `glyd run`, `glyd serve` and `/v1/glyd/info` (`model.recognised_from_files`, `info_version` 18) say that it was recognised from
  its files and has not been checked against a reference; no level of it is called lossless. Where a tensor, a config key or an option is not
  settled by the files, it is refused with every one of them named, and `glyd-engine intake` says `Verdict: recognised generically` or
  `Verdict: refused` with the list. Of the 145 configs the tests hold, 5 are recognised this way and each describes exactly as its family's builder
  does; none is read differently.
- Qwen3.8-2.4T-A95B's own chat template refuses a request that turns thinking off, in its words; its template, GLM-5.3's and the first
  DeepSeek-V4.1-Flash's (each differs from its family's other releases') are read by their families' tool-call rows. Kimi-K3.1-Pro's and
  Qwen3.8-2.4T-A95B's layer shapes have small models of their own in the GPU checks, and `glyd fit`'s recorded plans now hold DeepSeek-V4's
  DSpark releases. None of the largest releases (GLM-5.3, Qwen3.8-2.4T-A95B, Kimi-K3.1-Pro, DeepSeek-V4.1-Flash, the DSpark releases) has been
  loaded on the machines they need.
- `fit` on a machine of several GPUs prints one placement: what each GPU holds (a stage of layers with the embedding or the head, a slice of every layer, the whole model, or nothing) and its bytes, how the parts meet, and what the computer's memory holds; `fit --json` has it as `placement_gpus`. A model one GPU holds stays on one GPU, so every layer across several is planned only where none holds it. A machine file says whether its GPUs reach each other directly (`"peer": true` or `false`); where it does not say, datacenter GPUs (A100, H100, B200) do and other cards (GeForce, L4, workstation cards) do not, and their models are cut into stages.
- A family of the described layers with a mixture of experts now runs at penguin (lossless) where its GPU does not hold every expert: the experts it has no room for stay in the computer's memory, as released, and are copied to the GPU as the router asks for them, as the lossy levels already did. `fit` offers it as the same step of the ladder, asked first (the misses are copied in, so no speed is said until it has run on the machine), with the computer's memory counted with the system's margin. Mellum 2.1 12B on an RTX 4080 SUPER (16 GB) is one: `glyd run JetBrains/Mellum2.1-12B-A2.5B-Instruct:penguin --yes` loads it with 47 of each layer's 64 experts on the card and 14.9 GiB of them in the computer's memory, and made 111 tokens a second there (kestrel, whole on the card, 264). With no level named, a level the GPU holds whole (kestrel there) is still taken first; where none is held whole, penguin with its experts in the computer's memory now comes before a lower level with them there (North Mini Code on an RTX 4080 SUPER, which was planned at kestrel).
- Embedding models are served: `glyd serve` of a release whose files say how its token rows are pooled (sentence-transformers' `modules.json`, its Pooling module's `config.json` and a Normalize module, or a `pooling` key in `config.json`) answers `POST /v1/embeddings` (a string, a list of strings, token ids or lists of them; `encoding_format` float or base64; `dimensions` where the release allows a cut) and Ollama's `/api/embed` and `/api/embeddings`. Pooling by the first token, the mean, the maximum, the last token and sentence-transformers' other modes, normalised where the release says so. A model whose config says `is_causal: false` reads its input both ways, in one pass. Ministral 3 is read alone, as Nemotron 3 Embed has it. A model that writes text refuses the embedding routes in words, and an embedding model refuses requests for text. Rerankers and encoder (BERT-style) models are not served yet.
- `glyd run`, `glyd serve` and `glyd service` write a record of a crash on this computer when they end by a panic, or by an engine error nothing can go on after (the GPU's
  context lost): a small text file in `crashes/` of glyd's state folder (`$XDG_STATE_HOME/glyd`, else `~/.local/state/glyd`), with the version, the flags, the GPU and driver, the
  panic's message and place, and the last lines of the engine's own log where it has one. No prompt, no path under your home folder and no token is in it (a flag's value is kept only
  where it is a number or a time), the last 5 are kept, and nothing is sent anywhere. `glyd doctor --report` ends with the latest record (without the log's lines). `GLYD_NO_CRASH_RECORD=1`
  turns it off. The opt-in public table of machines and models that work is not part of this.
- A sliding latent attention layer (Hunyuan's and dots3.note's sliding layers) keeps only its window and a prompt chunk of keys in memory
  when serving, as a sliding layer of plain attention does: its older pages go back to the pool, and `fit` counts it by its window. A
  sequence of dots3.note took a whole context of latents on each such layer before. Those layers' pages stay 16-bit with `GLYD_KV=lossless`.
- A tool call held to its schema now has every key the schema's `required` names, in every call format: the XML of Qwen3.5 to Qwen3.8 and Nemotron 3, GLM's keys and values, DeepSeek-V4's DSML, Muse's ATEM and Kimi-K3's tags took the parameters in any number, so a forced call could be `{}` (a random Qwen3.8-layout model wrote it at 17 of 20 seeds). The parameters are now held as the JSON grammar holds an object of the schema: in the schema's order, each required one there, none twice. Hermes JSON and Gemma 4's calls held `required` already.
- `glyd run` and `glyd serve` say in one line where a newer release is out, at most once a day: they ask where the repository's `releases/latest` sends, in two seconds at the
  most, and nothing is downloaded (`glyd update` moves to it). `GLYD_NO_UPDATE_CHECK=1`, or `update_check = false` in the config file's `[global]`, turns it off; it is never made
  with `--offline`, `GLYD_OFFLINE` or `HF_HUB_OFFLINE`, nor where `CI` is set, and nothing that goes wrong with it is said.
- `/v1/glyd/info` says what the chat template writes around a tool's answer and around a tool in the list of tools (`tool_calls.result_marks` and `tool_calls.list_marks`, each
  `{"open": ..., "close": ...}` or null; `info_version` 17). They are said, not used: a request is answered as it was.
- `glyd service` answers an error of Ollama's routes (`/api/show`, `/api/chat`, `/api/generate` and the rest under `/api/`: a model that fails to load, a name that is not
  downloaded, a missing key) as Ollama does, `{"error": "..."}`; it answered in OpenAI's shape, which an Ollama client does not read.
- `install.ps1 -Uninstall` (`& ([scriptblock]::Create((irm https://getglyd.com/install.ps1))) -Uninstall`, or `$env:GLYD_UNINSTALL = '1'` before `irm ... | iex`) takes out
  `glyd.exe`, `glyd-engine.exe`, the engine's licence and GPU libraries from the install folder, and the folder's entry on your user PATH; the models, the cache and the config
  file stay, and it says where they are. It has not been run on a Windows computer yet.
- The user guide has a fit calculator, "What fits on a machine": pick a release and a machine (one of `fit`'s presets, or one with its GPUs'
  count, their memory or the computer's free memory changed) and the page shows what `glyd fit` says, its table, its text and the command to
  run it on a computer. The answer comes from `fit`'s own planner built for WebAssembly and run in the page; a pasted `config.json` is planned
  too. `fit --machine FILE` reads the machine file the page writes for a changed machine.
- The dense families besides the Qwen3.5 layout run larger than the GPU's memory: where no level of a dense model of the plain
  dense kind (Llama's, Mistral's and Qwen's dense decoders) or of a family of the described layers (Granite, Domyn Edge,
  Ricursive, Muse Glimmer and the others) fits the card, Glyd keeps the matrices of its last layers in the computer's memory and
  copies each layer to the GPU before it runs, as it does for the Qwen3.5 layout. The answers are the same bits as with the whole
  model on the GPU. It works at penguin too, the lossless packs copied as they are, so a named `:penguin` that does not fit loads
  with more layers there instead of being refused. `glyd fit` shows the step, `glyd run` asks first and `glyd serve` takes it with
  `--yes`; with no level named the level that keeps the fewest bytes there is taken. A model of looped depth, and penguin of a
  model released in FP8, keep every layer on the GPU and say why.
  Granite 4.2 30B (16.6 GB at wren), which `fit` refused on a 16 GB card, answers there at wren with 17 of its 64 layers in the
  computer's memory.
- Docker images: `ghcr.io/surya-koritala/glyd` (glyd with the engine, on NVIDIA's CUDA base image with cuBLAS) and `ghcr.io/surya-koritala/glyd:cpu` (the compression program), for amd64 and arm64, built from each release's signed tarballs and pushed when a release is published: `docker run --gpus all -p 8000:8000 -e GLYD_API_KEY=KEY ghcr.io/surya-koritala/glyd serve MODEL --host 0.0.0.0`.
- `install.sh --uninstall` (`curl -LsSf https://getglyd.com/install.sh | sh -s -- --uninstall`) removes the program, its links and the background service, and keeps your models, cache and config.
- winget: manifests for `Glyd.Glyd` are generated from each release (`scripts/winget_manifest.sh`); `winget install Glyd.Glyd` works once the package is accepted into winget's repository.
- Connecting tools has the settings for the OpenAI Agents SDK and LlamaIndex agents (the base URL, the key, and the one thing each needs besides), and the GPU job runs both through a forced tool call, the result sent back and the model's reply (the Agents SDK on chat completions and on Responses, LlamaIndex streamed and not), holding each call to the schema the framework sent. The client checks' forced calls have a seed and a token budget past what a call takes, so a call cannot end half-written.
- GGUF files of four more families load (#557): GLM-5.3 (`glm-dsa`), GLM-5.3-Flash (`glm5-next`), Ling (`bailingmoe3`) and Nemotron 3's
  mixture of experts (`nemotron_h_moe`). `glyd run`, `serve` and `fit` take a 16-bit or a quantized file of them as they take the release; before,
  each was refused.
  - llama.cpp's converter stores the latent attention's kv_b product of GLM-5.3, GLM-5.3-Flash and Ling as two tensors (each head's key rows
    turned, and its value rows): the reading joins them back into the release's one tensor, bit for bit from a 16-bit file.
  - GLM-5.3's and Ling's draft layer is read as the draft head the release's description has; GLM-5.3-Flash's and Nemotron 3's is left, as their
    descriptions leave it.
  - A_log, which the converter stores as exp(A_log) (Ling) or -exp(A_log) (GLM-5.3-Flash, Nemotron 3), is read back within an ulp of the release's,
    and the run says so.
  - Still refused, with the reason: Qwen3.8 Flash-Next (the converter joins the n-gram embedding's shards into one table and moves its hash
    constants, int64 tensors of the release, into the metadata), and the dense form of Nemotron-H (`nemotron_h`), whose MLP layers the engine
    does not run.
  - Not proven on a real file: every check is the family's small random model written as a GGUF in the tests and read back.
- DeepSeek-V4.1's tool calls are read: its release's chat template writes DSML as `<｜DSML｜ calls>` (a space, and `calls`), which the row written for
  DeepSeek-V4 did not read. Found by comparing the row derived from each family's template with the written one, now done for every template the
  tests hold.

## v0.37.0 — 2026-12-07

- Quantized safetensors checkpoints load and answer (#178). `glyd run`, `serve` and `fit` take a Hugging Face repo or directory whose
  config.json names one of these stored forms; before, each was refused as "already quantized".
  - AWQ at 4 bits in the GEMM layout (AutoAWQ, GPTQModel), GPTQ at 2, 4 or 8 bits (AutoGPTQ and GPTQModel, the `gptq` and `gptq_v2`
    formats, with or without `g_idx`), ModelOpt NVFP4, and compressed-tensors' `pack-quantized` integer weights at 2, 4 or 8 bits (with
    or without zero points and `weight_g_idx`). Each matrix is decoded to the values the format's readers compute from its codes, scales
    and zero points and held as bf16, rounded to the nearest; the model then loads as a 16-bit one does.
  - Refused by name: AWQ at other bits, in the GEMV layout or without zero points; GPTQ at 3 bits or in the Marlin layout;
    compressed-tensors' other integer forms, quantized activations, sparsity and transforms.
  - The weights are the checkpoint's quantized ones: the model is as lossy as the checkpoint, and no command calls it lossless. The
    commands say so when they read it; `fit`'s quality line and `/v1/glyd/info` (`model.checkpoint_quantized`, `level.lossless` false;
    `info_version` 15) say it again.
  - Memory and speed are a 16-bit model's: nothing runs from the packed integers on the GPU yet. The first run decodes the checkpoint
    into the cache (`$GLYD_CACHE/quantized/`, 2 bytes a weight).
  - On an RTX 4080 SUPER, against vLLM 0.30.0 on the same repo (same prompt ids, greedy): MiniCPM5-2B's AWQ INT4 release, the likeliest token
    the same at 255 of 257 places, and a Granite 4.2 3B compressed-tensors INT4 release at 304 of 306, every miss a near tie; log-probabilities
    0.078 and 0.082 nat apart on average (benchmarks/gpu/rtx4080s-quantized-safetensors-2026-12-07).
  - A dense Llama-layout config saved by transformers 5 (the rotary base in `rope_parameters`) is read; before, it was refused for no
    `rope_theta`.
- `glyd update` moves an install made by `install.sh` or `install.ps1` to the latest release, or to the one named (`glyd update 0.36.1`, to go back):
  the release's files for this computer, each checked against the release's `SHA256SUMS` and its Sigstore signature (cosign, as `install.sh` checks
  it), laid out beside the install, started once, and put in place in one step. `--check` says what is installed and what is newest and changes
  nothing. A `glyd` that Homebrew, pip, uv or cargo installed is not replaced: the command that updates it is said. Offline it refuses in words;
  models and the config file are not touched.
- An unmodified Ollama client can pull and delete models through `glyd service`: start it with `--allow-pull --allow-unsigned-local`, then
  `OLLAMA_HOST=127.0.0.1:PORT ollama pull NAME` shows its progress bars and `ollama rm NAME` removes the model from Glyd's store. The
  flag lets only Ollama's own routes go without the account's secret, and only from this computer; from another computer the secret is
  still needed. It is off by default.
- A pull through the service first says what `glyd fit` says of the model on this computer: the level that will load, or why nothing
  does. The pull goes on either way.
- `ollama stop` and `ollama rm` unload the model on `glyd serve` and `glyd service` instead of running an empty generation.
- A dense model larger than the GPU's memory runs: where no level of a Qwen3.5-layout dense model (Qwen3.5, Qwen3.6, Qwen3.8) fits
  the card, Glyd keeps the matrices of its last layers in the computer's memory and copies each layer to the GPU before it runs. The
  answers are the same as with the whole model on the GPU, bit for bit; every token is slower. `glyd fit` shows the step with its
  layers, their size and the expected cost; `glyd run` asks before it takes it, and `glyd serve` takes it with `--yes`. With no
  level named it runs at the level that keeps the fewest bytes there; a level you name is held. Where the computer's memory does
  not hold the layers beside the margin kept for the system, the refusal says how much is missing. Qwen3.8-27B, which `fit` refused
  on a 16 GB card, runs there at wren: `run` with 10 of its 64 layers in the computer's memory at about 9.6 tokens/s, `serve` for 4
  users with 20 at about 5.4. One GPU, the kestrel, linnet and wren levels; penguin and the other dense families do not have the
  step yet.
- When another program takes GPU memory while a model is served, generation goes on: what serving uses is made at load, and a step that still
  finds no memory sends its requests back to wait and run again (slower, never a crash, no request dropped). A request held back for 30 seconds
  gets 503 with `Retry-After: 5`. `glyd ps`, `/v1/glyd/info` (`memory.pressure`) and `/v1/glyd/status` say how much memory was taken and since when.
- Ibis's model runs through `glyd` like any other: `glyd run qwen3.8-flash-next`, `glyd serve qwen3.8-flash-next` and
  `glyd pull qwen3.8-flash-next` download its published packs (the weights outside the experts and one pack of experts) and load them at
  the hummingbird level. Its three modes are tags on the name: `:precise` (the one a name with no tag takes), `:best` and `:fast`;
  `:penguin` is still the release itself. A model and one of its sizes can be written as one word (`qwen3.8-flash-next` for
  `qwen3.8:flash-next`). An install made by Ibis's earlier scripts keeps its download: it is in the Hugging Face cache already.
- `glyd serve MODEL --page DIR` serves the chat page in `DIR` in place of the built-in one, with the computer's live numbers at
  `/v1/glyd/status`. Ibis's page (`--page ibis/tools`) renders tables, code and diagrams and runs the model's HTML in a sandboxed frame.
- `ibis/setup.sh`, `ibis/setup.ps1` and the scripts in `ibis/tools` call `glyd` (`glyd pull`, `glyd serve`, `glyd bench`) and install Glyd
  with its own installer. `GLYD_CTX`, `GLYD_USERS`, `GLYD_GPUS` and `GLYD_QWEN` still work and print what each is now.
  `tools/bench.sh` writes `bench-report.json` (it wrote `bench-report.md`). Two cards (`GLYD_GPUS=0,1`) and the MCP server still use the
  model's earlier programs inside `glyd-engine` (`qwenserve`, `qwenmcp`), which are superseded and stay until those two have moved.
- GGUF files of three more families load (#557): Cohere's mixture of experts (`cohere2moe`), MiniMax M3 (`minimax-m3`) and Muse Glimmer
  (`muse-glimmer`). `glyd run`, `serve` and `fit` take a 16-bit or a quantized file of them as they take the release; before, each was refused
  as not mapped yet.
  - Muse Glimmer's file holds the scale of its normed queries and keys as a tensor's values, so a plan of a file that is not downloaded
    (`glyd fit` on a Hub repo) asks for the download.
  - Still refused, each now with what stands in the way: GLM-5.3, GLM-5.3-Flash and Ling (llama.cpp's converter stores one product of the
    latent attention as two tensors, which the engine does not join yet), Qwen3.8 Flash-Next (the converter joins the n-gram embedding's
    shards and moves its hash constants into the metadata) and Nemotron 3 (its Mamba-2 layers are not mapped yet).
  - Not proven on a real file: every check is the family's small random model written as a GGUF in the tests and read back.
- A context longer than 40,960 tokens: the plain dense family (Llama, Mistral and Qwen layouts) was held to 40,960 tokens
  whatever the model's own limit, and now takes `--context N` up to the model's limit like every other family, its keys and
  values counted in the plan (`glyd fit MODEL --context N` says what it takes, or that it does not fit). A context past the
  model's own limit is still refused, with the limit in the message. Seen on an RTX 4080 SUPER (16 GB): LFM3-1.7B served at
  `--context 131072` found a fact planted at the start of a 102,789-token prompt and of a 127,534-token one (first token after
  9.5 s and 13.3 s), in 4.5 GiB of the card for one user (#181; `benchmarks/gpu/rtx4080s-long-context-2026-12-07`).
- Quantized GGUF files load and answer (#177). `glyd run`, `serve` and `fit` take a Q4_K_M, Q5_K_M, Q6_K, Q8_0 or Q4_0 file (or a directory or a
  Hub repo of them) of every family read from GGUF; before, every quantized file was refused.
  - Each tensor is read by its own type (a Q4_K_M file mixes Q4_K and Q6_K and keeps its vectors in F32; an embedding or a head of another type
    than the rest is read as it is): Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K and Q6_K are decoded to the values llama.cpp computes
    from the same blocks, and held as bf16, rounded to the nearest. A file with another type (the IQ and ternary types, MXFP4, NVFP4) is
    refused, naming the types it holds.
  - The weights are then the file's quantized ones: the model is as lossy as the file, and no command calls it lossless. The commands say so
    when they read the file; `fit`'s quality line of penguin, `/v1/glyd/info` (`model.gguf_quantized`, `level.lossless` false; `info_version`
    14) and the Ollama list's name (`lfm3-1.7b:q4_k_m`) say what the file is, and `glyd ls` lists a repo of GGUF files as `gguf` with its
    files' quantizations.
  - Memory and speed are a 16-bit model's at the level it runs at, not the file's: nothing runs from the quantized blocks on the GPU yet. A
    Q4_K_M file of a 1.7B model (1.0 GiB) plans 2.2 GiB of weights on the GPU at penguin. The first run decodes the file into the cache
    (2 bytes a weight); where the release itself is on the Hub, its own weights take the same memory and are lossless.
  - Of several files the BF16 one is taken, else F32, F16, then the quantized one nearest the release (Q8_0, Q6_K, Q5_K_M, Q4_K_M ...);
    `MODEL:Q4_K_M` names one of a directory's or a repo's files by its quantization, as llama.cpp and Ollama do.
  - On an RTX 4080 SUPER, LFM3-1.7B's Q4_K_M and Q8_0 files against llama.cpp on the same file (same prompt ids, greedy, repetition penalty
    off): the likeliest token the same at 293 of 297 and 376 of 378 places, every miss a near tie, log-probabilities 0.087 and 0.090 nat apart
    on average and 0.78 and 0.83 at most. llama.cpp computes a quantized tensor on 8-bit activations; against llama.cpp computing the same
    decoded weights in floats it is 384 of 386 and 373 of 375, 0.060 and 0.069 on average, and llama.cpp's quantized run is as far from that
    run of itself. Blocks cut from the files decode to llama.cpp's own values bit for bit. The first start of a file took 9 to 13 s
    (benchmarks/gpu/rtx4080s-gguf-quantized-2026-12-06).
- `glyd doctor --report [MODEL ...]` prints a short report that is safe to post in public: the lines about the computer (system, CPU,
  GPU, driver, memory, the backends, the sample plan), the verdict, and the models named after the flag. It holds no folder, no path
  under the home folder, no token, no environment, no logs and no model's name that was not given. It is made only when asked for
  and sent nowhere.
- `glyd doctor` prints two more lines, first: `system` (the operating system, the kernel's release, the architecture) and `CPU` (the
  processor's model and the threads the process may run on). What the system does not say is `unknown`; neither line is ever a
  failure. `doctor --json` has them as `kernel`, `cpu` and `threads`. docs/doctor.md explains every line `doctor` can print: what it
  shows, when it counts as a thing to fix, and the fix.
- The warning of `--load-mode lock` under a lock limit that is too low, and `glyd doctor`'s `locked memory` line, say on Linux each
  thing to run to raise the limit: `ulimit -l unlimited` in the shell that starts glyd, the line `* - memlock unlimited` in
  /etc/security/limits.conf where the hard limit is lower, `--ulimit memlock=-1:-1` for a container, and `LimitMEMLOCK=infinity`
  under `[Service]` in the service's unit with the two `systemctl --user` commands that apply it. The server still warns and serves.
- `glyd serve` answers `POST /api/create` and `POST /api/copy`, which were 501: a variant over the model it runs is kept in the
  model store, as `glyd create` and `glyd cp` keep one and as `glyd service` answers the same requests. The two write the store, so
  they are held as the service's are: from this computer's own address, with the account's secret in `X-Glyd-Auth` (403 without
  it; the API key does not stand in for it). A variant over another model is 404 with what makes it. The server goes on serving
  what it was started with; `glyd serve NAME` or the service runs the variant.

## v0.36.2 — 2026-12-06

- `glyd fit` says a level's speeds are "measured" only where this model has run at that level on this GPU (`measured: N replies of this model at
  this level on this GPU`). Once any model had run on a GPU, every other model's speeds there were said to be "measured: the runs on this GPU",
  before a first run of it. They are a prediction scaled by those runs, and now say so: `predicted, and scaled by what the runs kept on this GPU,
  any model's, reached against their predictions (...)`. The figures are unchanged.
- A model packed by an earlier glyd is brought up to date where it lacks what this one keeps. A copy of LFM3-VL that 0.36.1 packed holds the text
  model alone; this glyd took it as the model's copy and answered text alone from it ("images are off: ... no tensor
  model.vision_tower.patchifier.weight"), while a fresh cache read images. A kept copy is now checked against the tensors a save made today keeps
  as they are; where some are missing it is made again from the release's files, once, and the first lines say so: `The packed copy of NAME was
  made by an earlier glyd and lacks tensors this one keeps (model.vision_tower.patchifier.weight and 42 more): packing it again for this GPU ...`.
  Where the release's files are no longer all on the computer the copy is used as it is, for text, and the line that says images are off also
  says what to run: `glyd pull ORG/NAME`, then start again. A copy made by this glyd is never made again for this.
- With no level named, the line that says which level `run`, `serve` and `prepare` took now says that it is lossy: `No level was named: NAME runs
  at the kestrel level, which is lossy (about 6.5 bits a weight, not the release's weights bit for bit): the first of its levels that loads on this
  machine (penguin: ...). Name a level to hold it: MODEL:kestrel`. The rule is unchanged: no level named is the first level that loads, taken
  without a question; a level you name is that level or a refusal.
- `glyd fit MODEL` no longer says the opposite. With no level named its ladder started at penguin and printed the lower level as a step that
  "asks first" and that a run with no terminal refuses without `--yes`; `run` never asked. The ladder now starts at the level `fit` chose, the one
  `run` takes, and `fit` prints the same `No level was named` line. The guide's pages on levels and the first run said an untagged `run` uses
  penguin and asks before a lower level; they now say what the commands do. `glyd help run` no longer calls penguin "the default".
- `glyd run MODEL --prompt "..."` answers on a model that thinks by default. Such a model (Granite 4.2 3B's template opens the thinking unless told
  not to) could think through the whole reply, and the command ended with "The model was still thinking when it ran out of room" and status 1. A
  prompt answered once now gives the thinking at most half of the reply's room (the reply is 2,048 tokens at most, or what the context has left):
  there the thinking is closed for the model, as the server's `--reasoning-budget` closes it, and the answer follows; a line says so. `run` reads
  `--reasoning-budget N` (that many tokens; 0: none; -1: no bound, as before) and `--max-tokens N` (the reply's most tokens), which it took and
  did not read. `--no-think` is as it was. The same bounds go with a prompt answered once through the service. A model whose thinking marks are
  not tokens of their own is not bounded, as on the server.
- A flag that no command reads is refused, on every command, before anything is read, downloaded or started: `glyd serve MODEL --exact-reply`
  says "serve: --exact-reply is not a flag of glyd's, and nothing was started. Did you mean --exact-replies? glyd help serve lists this command's
  flags" and exits 1. Until now such a flag was dropped without a word: a slip of the hand, or a flag of a later release given to an older one,
  started a server without what the flag asked for. `--max_tokens` is answered with `--max-tokens`. A flag that another command reads is still
  taken by every command (only `--json` and `--machine` are refused on a command that does not take them).
- A long prompt is read faster on models with a mixture of experts, with every reply as it was. On an RTX 4080 SUPER a 6,000-token prompt's
  first token comes at 0.160 s where it came at 0.202 s on Granite Swash 3B (37,500 prompt tokens a second for 29,700; at kestrel 0.145 s for
  0.171 s), and at 0.527 s for 0.580 s on Mellum 2.1 12B at kestrel; a 2,000-token prompt's at 51 ms for 67 ms on Swash and at 166 ms for 184 ms
  on Mellum. Short prompts, decoding, 16 users at once and dense models are as they were.
  - The experts' two products of a prompt now run on a tiled kernel where an expert has many of the prompt's tokens (from 96 pairs of token
    and expert an expert for the first product, 64 for the second): 128 pairs of an expert a block, a weight unpacked once for them. It adds
    every sum in the order the kernel for a few tokens does, so a token has the same bits by either, at every level: no stored reference or
    pin moved, and `glyd-engine moecheck --kernels` holds the two to the same bits (the GPU job runs it on small random models at the four
    levels; on Granite Swash 3B at penguin and kestrel and Mellum 2.1 12B at kestrel, 2,352 products and 7.8 billion values, none differs).
  - On GeForce Ada (RTX 40 series) alone, where it was measured; other GPUs, and AMD's, run the experts as before. A model whose layers have
    few experts of few rows (their products split over blocks today) keeps the kernel it had.
  - Still behind: Swash reads a 6,000-token prompt 1.4 times slower than vLLM's bf16 (1.75 times before).
    `benchmarks/gpu/rtx4080s-experts-prompt-kernel-2026-12-06` has every figure, the crossover, and what was tried and was no faster.
- A long prompt is read faster on models with sliding-window layers, and on those whose attention has sinks. On an RTX 4080 SUPER a 6,000-token
  prompt's first token comes at 0.20 s where it came at 0.41 s on Granite Swash 3B (29,700 prompt tokens a second for 14,500; at kestrel 0.17 s
  for 0.38 s), and at 0.58 s for 0.65 s on Mellum 2.1 12B at kestrel; a 2,000-token prompt's at 67 ms for 82 ms on Swash. Short prompts,
  decoding, 16 users at once and dense models are as they were, and so is every reply.
  - The host tier of KV pages copied a prompt's own blocks to the computer's memory between its passes a ring's 8 KiB at a time, with the GPU
    idle: about 50 ms before each pass after the first on a model with sliding-window layers. The blocks of a pass are now copied together,
    out of the GPU's memory before the pass and into their place beside it. The first such copy of a server makes 64 MiB of page-locked memory.
  - An attention with sinks ran a prompt's rows one dot product at a time; with heads of 64 or 128 it now runs them on the tensor cores, as the
    other attentions do.
  - Not changed: the experts' own products, which are most of what is left (Swash still reads a long prompt 1.75 times slower than vLLM's
    bf16). `benchmarks/gpu/rtx4080s-long-prompts-2026-12-06` has every figure, where the time went, and the kernel that part needs.
- `--exact-replies` (on `serve` and `service`, with `GLYD_EXACT_REPLIES` and `exact_replies` in the config file, in `[global]` or a
  model's section; on `run` the flag alone, as `--host-margin` is read there; off by default): a
  request's reply is the same bits, tokens and log-probabilities, whether it runs alone, beside other requests, arrives while others
  decode, is asked a second time, or is a conversation's next turn going on from what the server kept. Requests are still batched and
  kept prompts still gone on from, which `GLYD_ENGINE_BATCH_PREFILL=0` gives up. A row is computed by what it is and not by the pass's
  rows (a row that decodes by the step product, a prompt's row by one tile of the prompt kernel a launch), and the cache is gone on from
  where it holds prompts alone (docs/serve-api.md, "Exact replies"). The mode is in the replies' `system_fingerprint` and in
  `/v1/glyd/info` (`defaults.exact_replies`, `info_version` 13). A server without the flag runs as it did.
  - Held for a model on one GPU whose layers are dense attention over every key and gated MLPs (the plain dense family), at every
    level. Refused at the start, in words, for a model with experts, recurrent layers, latent or compressed attention, a sliding window,
    images, a draft model, more than one GPU, layers in the computer's memory or 12-bit KV pages; and on a GPU whose kernels do not
    pass the dozen passes the server compares at its start.
  - On an RTX 4080 SUPER, Granite 4.2 3B at penguin, prompts of 10 to 6,000 tokens, greedy and drawn at temperature 0.8 with a seed:
    3,328 replies on 15 new servers (16 at once, arriving 20 and 150 ms apart, arriving while others decode, asked two and three times,
    a next turn after its first) were the reply alone, tokens and every listed log-probability, 3,328 of 3,328; the default gives 5 to 7
    of 16. The same at kestrel: 1,024 of 1,024. A second ask found 22,452 of 22,483 prompt tokens in the cache. Granite Swash 3B
    (experts) is refused at its start, in words (benchmarks/gpu/rtx4080s-exact-replies-2026-12-06).
  - What it costs there: decoding nothing (one user 125.9 tokens a second with and without); a 6,000-token prompt's first token 0.57 to
    0.73 s; at 16 users 2% of the tokens a second (1,560 to 1,528) and a first token 95 to 133 ms (median) and 137 to 203 ms (95th
    percentile); a conversation's next turn reads the last reply again.
  - `glyd-engine roundcheck CASE --exact` and `usercheck CASE --exact` hold it on every pull request, on random models at each level.
- `glyd-engine usercheck --ref` (development builds, and the M2 gate's `logits-vs-ref` step) holds a release at the lossless level to a
  bound in the size of its own logits. Its bound was the layer kinds' (KL mean 1e-4, largest 2.5e-4), set on the random test models, whose
  logits are small. A release's largest logits are 8 to 32, where a bf16 is 1/16 or 1/8 from the next: a row of float32 logits written in
  bf16 and nothing else is KL 8e-5 to 3.3e-4 from itself in the mean and 1.1e-3 at a row, so a faultless engine failed it. The check now
  prints that grid floor of the reference's rows and holds the rows to the kinds' bound or, where it is wider, to 8 times the floor in the
  mean and 100 times at the largest row. The random models keep the kinds' bound (a test holds every fixture to it).
  - On an RTX 4080 SUPER, granite-4.2-3b at penguin against the model in transformers 5.18.0 in float32 on the same token ids (128 rows
    of tokens by a rule, 256 of a text): Glyd 4.3e-4 and 8.7e-4 in KL, transformers in bf16 4.9e-4 to 5.6e-4 and 9.2e-4 to 9.8e-4. Glyd is
    as near float32 as transformers' own bf16 runs. The CPU reference of the layer kinds in f32 is transformers in float32 to KL 1.6e-11.
  - The guide says what lossless means (Choosing a level): every weight the release's, bit for bit; bf16 arithmetic and bf16 logits, which
    no two bf16 readers make the same to the bit. "Answers exactly as before" is gone from its first page.
  - The check draws its prompts from the model's own vocabulary. On a release whose vocabulary is not a multiple of 64 (Aion 1.0's 200,029)
    it drew them from the engine's padded width: `usercheck --ref-from FILE` was refused there ("its 16 prompts are not this run's 16"), and a
    prompt could hold an entry that is no token.
  - Open: LFM3-1.7B at penguin is 6.4 to 30 floors from the reference in the mean and about 200 at its worst row, past the new bound too;
    every layer passes the layer check, the block's post-norm on decode steps nearest its bound (1.98e-2 of 2e-2). No bf16 reader of that
    release was run beside it. Aion-1.0-Instruct-2.3B is 3.3 floors in the mean and 54 at its worst row.
  - Record: `benchmarks/gpu/rtx4080s-lossless-bound-2026-12-06`.
- Prompts that arrive together are read together. A server read a prompt of more than 64 tokens in a pass of its own, so the first tokens of 16
  requests sent at once came one pass apart; such prompts now share passes of up to 512 prompt tokens, the oldest first. On an RTX 4080 SUPER
  with 16 prompts of 100 tokens at once, the slowest first tokens (95th percentile) come at 147 ms where they came at 218 ms on Granite 4.2 3B, and
  at 82 ms where they came at 200 ms on Granite Swash 3B, the median at 95 for 115 ms and 59 for 107 ms, and all users' tokens a second are 3% and
  7% more. One request at a time is as it was: the same reply, the same speed, the same time to the first token of a 6,000-token prompt.
  - What it costs: with 4 prompts at once on Granite the median first token is 40 ms where it was 34 (the four now come together; the slowest
    at 46 ms where it was 54), and a user whose reply is being written while 8 prompts arrive waits up to 42 ms for one token where the wait was
    15 ms. `benchmarks/gpu/rtx4080s-prompts-together-2026-12-05` has every figure and the bounds that were tried.
  - Not changed: `GLYD_ENGINE_BATCH_PREFILL=0` (every reply the reply alone, bit for bit) still reads prompts one a pass, and so does a model
    whose sequences the server does not run in one pass.
- Granite Vision reads images. Its vision tower and projectors were left by name and the model answered text alone; an image part of a request
  is now read (asked here on the OpenAI chat API alone), one image or several, in the first turn or a later one.
  - An image is read as the release's processor reads it: a base tile and a grid of tiles of 384 pixels, so a large or a long picture keeps its
    detail. An image is up to 1,704 tokens of the prompt; `--image-pixels` does not apply to this model.
  - A message with an image reaches the model's chat template as a list of parts, as the release's processor gives it one. A message given as
    a plain string is written as transformers writes it, which for this template is after eight spaces: vLLM writes it without them, so the two
    are different prompts by a token.
  - `glyd fit` no longer counts a vision tower's tensors as weights on the GPU for this model and LFM3-VL: they are read for each image and
    held between images by no GPU.
  - On an RTX 4080 SUPER the release of 2026-10-14 answers image requests at penguin and at kestrel. With the repetition penalty off, its
    tokens at penguin are vLLM 0.30.0's on the same images and prompts, whose token ids are the same: the whole answer on six of seven
    prompts and 82 of 96 tokens on the seventh (two images). The pixel tensor is transformers' processor's to the bit for six images.
    Record: `benchmarks/gpu/vision-granite-2026-12-05`.
  - Not done: images where the model is split across GPUs (it is then served for text), and video.
- LFM3-VL reads images. Its vision tower and projector were left by name and the model answered text alone; they are now described, computed by a
  CPU reference and run on the GPU, and an image part of a request is read as for the engine's first tower (asked here on the OpenAI chat API alone).
  - The tower is described as stages (`TowerDesc`): how an image is cut into patches, the patch stage (a product and an RMS norm), layers of a
    gated depthwise convolution over the grid of patches or of attention under a 2-D axial rotary, each with a gated MLP, the projector (a
    LayerNorm, a block of patches as one row, two products with a GELU between) and the splice of its rows into the text at their places in the
    sequence. The description is lowered to steps the executor runs (`tower::lower`, `kernels/tower.cu`); a tower the kernels do not take is
    refused in words and the model is served for text.
  - The image processor's settings are read from `processor_config.json` where a release has no `preprocessor_config.json`, and an image part is
    written into the prompt as the model's own template writes one.
  - A save of the model keeps the tower's tensors as they are; a lossy level is lossy in the text model alone.
  - `glyd-engine towercheck MODEL IMAGE...` (development) holds each stage to the reference on the engine's own input.
  - On an RTX 4080 SUPER the release of 2026-10-19 answers image requests at penguin and at kestrel. With the repetition penalty off in both
    engines its tokens at penguin are llama.cpp's on the same image and prompt for 160 of 160 and 138 of 160 tokens (a prompt of text alone:
    160 of 160), and for a whole answer of 104 tokens on a larger picture; the prompts' token ids are the same, and the pixel tensor is
    transformers' processor's to the bit for four images. Record: `benchmarks/gpu/vision-lfm3-vl-2026-12-05`.
  - Not done: video, and a default of `--image-pixels` that is lower than the release's processor's own top bound, which makes an image over
    1,048,576 pixels fewer tokens than another engine reads it as.
- `fit` counts a mixture of experts' own time in a step, and says a wider range for one. With every expert on the GPU a step's time had no term
  for a layer of experts (its router, the choice, each chosen expert's products), and no calibration record is of a mixture of experts: Granite
  Swash 3B ran 21 to 27% under what `fit` said at every level on an RTX 4080 SUPER (452 tokens a second said at penguin, 344 made), Mellum 2.1 12B
  5 to 8% under. A layer of experts now adds 16 microseconds to a step, and such a plan's range is at least -11% to +8% of its speed, with the reason
  in the `speeds:` line.
  - The 16 microseconds are not a fit of one model and not a law. The two releases' own figures differ: 17 to 18 a layer closes Swash's lossy
    levels and 25 its penguin, about 7 closes Mellum's; a time a layer, a time a chosen expert and a share of the experts' bytes were each tried and
    none holds both. With 16, the fourteen runs measured (2026-12-05, `plancheck`, one user, 8,192 tokens of context, the median of 3; Swash at four
    levels, Mellum at kestrel, linnet and wren, each at about 1,000 and 6,800 prompt tokens) are predicted from 7.1% slow (Mellum at wren) to 11.3%
    fast (Swash at penguin, 6,798 tokens); the ten at lossy levels are within 7.9%. The range is those runs', outward. A third release was not run.
  - On the card, with no run of either model observed, `fit` now says Swash 376 tokens a second at penguin (335 to 414), 455 at kestrel (405 to
    501), 478 at linnet (426 to 526) and 503 at wren (448 to 554), where 344, 451, 467 and 486 were made at 984 prompt tokens; Mellum 242 at
    kestrel (216 to 266), 267 at linnet (238 to 294) and 298 at wren (265 to 328), where 258, 286 and 321 were made at 932.
  - Not changed: a dense model's speeds and bands (no record moved); a plan with experts in the computer's memory, whose time a layer of experts is
    its own figure (Nemotron 3.5 Bolt's record, 60 predicted and 24 to 40 made, is of that path, with experts copied as they are read, which `fit`
    does not price); the prompt rate, which `fit` said 35 to 53% too fast for Mellum (13,527 tokens a second, 8,830 to 10,022 made), and for
    Swash within 7% at its lossy levels and 13% too fast at penguin at 984 tokens, 74 to 91% too fast at 6,798.
- A release whose vocabulary is not a multiple of 64 loads on every family's layers, not the Qwen3.5 layout alone. The library packs a
  matrix whose rows are a multiple of 64; an embedding of other rows was held as saved, which no operation reads, and the model stopped as it
  started: "the embedding is not packed". Every lowering now pads the embedding and the head with zero rows to the next 64, the logits are that
  wide, and the entries past the vocabulary are masked, so none is ever a token: the plain dense layers (Aion 1.0's 200,029, Granite Docling's
  133,800, Domyn Edge's 115,272, Granite Speech's 100,353) and each other family's, whose releases today all have vocabularies that pack. The
  Qwen3.5 layout with experts (MiniCPM-V 4.7 35B's 248,144) was already padded with the dense layout: its lowering is the same one, now held by
  a test with experts, tied and with a head of its own. A head that already masks entries up to its last keeps them masked; one whose
  masked entries end before such a vocabulary's last is refused in words (no release has one).
  - On an RTX 4080 SUPER: Aion-1.0-Instruct-2.3B (2026-11-18; a tied head) stopped at "the embedding is not packed" before, and now serves at
    penguin, kestrel, linnet and wren at 8,192 tokens of context (186, 277, 311 and 356 tokens a second on short prompts), two fresh starts the same
    token for token and log-probability for log-probability on eight prompts' first eight tokens (a third session, whose long prompt was already
    in the cache, made the same tokens with other log-probabilities on that prompt, as the Granite Swash record found), its three short chats ended at the turn's end, no token past its
    vocabulary listed; the layer check on its own tensors along 800 real tokens passes (attention 1.08e-2 of 2e-2, the head 3.0e-3 of 1e-2).
    granite-docling-v2-500m (2026-07-24) stopped the same way and now serves at penguin. Small random models with 34 rows cut off their vocabulary
    stopped the same way and now serve and pass the layer check: the dense layers with a head of its own, GLM-5.3-Flash and Kimi-K3; Nemotron-H's
    passes the layer check (it has no tokenizer to serve with); the Qwen3.5 layout's with experts served before and after and passes it.
  - Not run on a GPU: the other families' lowerings with such a vocabulary (held by a test that lowers every fixture's config with one), a release
    with experts and such a vocabulary (MiniCPM-V 4.7 35B does not fit the card), a head of its own on a release (Granite Speech 5.0's is published
    in a form the downloader refuses).
  - Found and not changed: Aion-1.0-Instruct-2.3B with `--users 1 --ctx 4096` is refused at its start in other words ("their pools hold 256 blocks
    of 16 tokens of a group whose one sequence takes 257"); at 8,192 tokens and at the defaults it loads.

## v0.36.1 — 2026-12-05

- The layer check's CPU reference of the Qwen3.5 layout's Gated DeltaNet rounds where the layout's readers in bf16 round. Nothing served
  changes: the engine's arithmetic is the same, and what moved is what its checks are held to. The reference was the f32 function, where
  transformers and vLLM in bf16 hold as bf16 values each product's output (the queries, keys and values into the convolution, the gates'), the
  convolution's output, beta, the rule's output and the gated norm's (the l2 norms, the decay and the state stay f32), and the engine's kernels round
  at the same points but beta. On small random models the difference stays inside the bound; on a release's own tensors it does not.
  - On an RTX 4080 SUPER, the layer check on MiniCPM-V-4.7-1B's own tensors (released 2026-10-06; its text model is this layout) along 800 real
    tokens and 4 steps, no bound changed: with the f32 reference one of its 18 Gated DeltaNet blocks is past the bound on its decode steps
    (3.65e-2 against 3e-2), and 11 of the prompt's 14,400 delta-rule rows are as far from the reference by their own size (up to 4.1e-2), so it is
    not the decode path; with the readers' rounding points all 18 pass, the worst 6.23e-3, and one prompt row is past 3e-2 of its own size.
    As a control, the reference with the state rounded to bf16 as well (which no reader does) fails the check.
  - The whole layer check on the small models passes, and so does the whole logits check. The convolution's output is the point that matters most:
    the rule reads bf16 queries, keys and values on the GPU, and its normed output magnifies a last place of them where a head's sum cancels.
  - Recorded again, with no bound changed: the reference fixtures of the layout's five small models (every row; the bounds, notes and dates are the
    same), the hash of the reference's rows that holds the layout to the same bits on every computer, and the kinds' digest of the 27 recorded
    descriptions with a linear attention (no plan and no weight map moved).
  - Not changed: the other builders of a linear attention (AliceAI, Qwen4's experimental layout, Kimi, GLM, Ling) still name the f32 function.
    With these points their small models are nearer too (the worst Kimi delta attention 1.95e-2 with f32, 6.0e-3 with them), but their readers were
    not read here and no release of theirs fits this card.
  - Open: with these rounding points counted, the rounding noise of two of the layout's small models (`qwen35`, `qwen35-wide`) is just past a
    tenth of their bound (KL mean 1.02e-5 and 1.01e-5 against 1.0e-5), which their draws were not chosen under. They are listed as open, not
    passed: a new draw of each needs its engine pins recorded again on a GPU.
- A GGUF file's sampling defaults are the model's, as a release's `generation_config.json`'s are. The keys `general.sampling.*` are what the file's
  converter wrote of the release's recommended sampling, and llama.cpp samples a request that names none with them; Glyd read none of them, so the
  same model answered a request with no temperature at 1.0 from its GGUF file and at the release's own from its safetensors. They are now read the
  way a release's are, and a request's own values and the operator's flags (`--temperature`, `--top-k`, `--repetition-penalty`, ...) still come
  first: `temp`, `top_k`, `top_p`, `min_p` and `penalty_repeat` as `temperature`, `top_k`, `top_p`, `min_p` and `repetition_penalty`;
  `penalty_last_n` as the tokens the penalties look back over (-1: all of them; a file that does not give it leaves the penalty over the whole
  context, as the release's `repetition_penalty` is, where llama.cpp looks back 64 tokens); `xtc_probability`, `xtc_threshold`, `mirostat`,
  `mirostat_tau`, `mirostat_eta`; and `sequence` as the samplers' order. `fit`, `run` and `serve` of a GGUF say which were taken in one line, and
  say in words each one that is not: a key of the group this engine has no sampler for, a value of another type, an order with a name that is no
  sampler here. A release's `generation_config.json` is read for `min_p` too.
  - LFM3-1.7B's 16-bit file gives a temperature of 0.1, a top-k of 50 and a repetition penalty of 1.1: served from the file, a request that names
    none is now sampled with them, as from the release. A directory made of a GGUF by an earlier version is made again (the reading's version is 2).
  - On an RTX 4080 SUPER, the release (LiquidAI/LFM3-1.7B, 2026-10-23) against its `LFM3-1.7B-BF16.gguf` at penguin, the record's eight prompts at
    temperature 0 and nothing else set: before, the same prompt ids and 0 of 8 replies the same (the release's penalty of 1.1 moved its greedy
    choice at the second or third token; the file's was not read), and of three prompts asked with no sampling field and one seed two gave other texts;
    after, 8 of 8 replies the same with every log-probability equal (451 of 451 places), and the seeded replies byte for byte the same.
    `fit` of the file says: "the file's sampling defaults are the model's here: top_k 50, temperature 0.1, repetition_penalty 1.1".
- A release of the Qwen3.5 layout whose vocabulary is not a multiple of 64 loads. MiniCPM-V-4.7-1B (248,094 tokens; MiniCPM-OCR-1.0 has
  248,100) stopped at its first step, at every level, in `run`, `serve` and the layer check alike: "the embedding is not packed". The library
  packs a matrix whose rows are a multiple of 64; the embedding and the head of such a vocabulary were held as saved, and no operation reads an
  embedding held so. They are now padded with zero rows to the next 64 and packed, the logits are that wide, and the entries past the vocabulary
  are masked, so none is ever a token. The small models of the layout all had vocabularies that pack.
  - On an RTX 4080 SUPER the release (2026-10-06) serves at penguin, kestrel, linnet and wren, repeats exactly, ends its three short chats at the
    turn's end (4, 30 and 13 tokens), and lists no token past its vocabulary; the layer check on its own tensors along 800 real tokens passes.
  - Not changed: the layout with experts and the other families' lowerings were not looked at for the same shape.
- The computer's memory a plan needs is counted in full, and a machine that runs other things can say so. A level that keeps experts in the
  computer's memory needed them and 6 GiB free; the server holds more than its experts (Nemotron 3.5 Bolt's held 2.5 and 3.0 GiB over them at
  its peak at wren and linnet), which came out of those 6 GiB, and its kestrel was planned as loading on a 60.9 GiB machine with 0.7 GiB to
  spare. The need is now three parts: the experts; the server's own besides them, 1 GiB and a twentieth of the experts, at most 4 GiB (an
  allowance measured on that one model at two levels, whose peaks were 2.5 and 3.0 GiB: a larger server's own use is not measured, and nothing
  measured supports more); and the margin kept for the system: 6 GiB, or a tenth of the computer's memory where that is more, at most 16 GiB.
- `--host-margin GIB` (`GLYD_HOST_MARGIN`, `host_margin` in the config file) sets the margin, on `run`, `serve`, `service`, `fit` and
  `prepare`, over the 6 and the 16 GiB either way: more on a computer that runs other programs (the plan reads the memory free at one moment and keeps nothing for what they take
  later), less on one that runs nothing else.
- `glyd fit` prints, for each level that loads from the computer's memory, what it holds there and what it leaves: `The computer's memory
  (60.9 GiB in all, 56.9 GiB free; 6.1 GiB kept for the system and other programs: --host-margin GIB sets it):` and a line a level, `linnet
  42.4 GiB of experts and 3.1 GiB the server's own: 11.4 GiB left of 56.9 GiB free, 5.3 GiB over the margin` (`host` in `--json`).
- A level that loaded before and no longer does says why with the three parts and the flag: `it needs 59.6 GiB of the computer's memory (50.1
  GiB of experts, 3.5 GiB the server's own besides them and 6.1 GiB kept for the system, which --host-margin GIB sets) ... and this computer
  has 56.9 GiB free`. On the 60.9 GiB machine Bolt's kestrel is refused so with nothing else running; linnet and wren load. In a container
  limited to 50 GiB its linnet (51.6 GiB needed) no longer loads without `--host-margin`.
- `glyd doctor`'s memory line gives the same margin.
- In a container (or under any control group) with a memory limit, the computer's memory in all is the limit, not the host's: the tenth is of
  what the server may ever hold.
- Nemotron 3.5 Bolt's release packs as downloaded. In 0.36.0 `glyd prepare` and `glyd serve` of `nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-BF16`
  stopped after five seconds at every lossy level with `config.json: no num_hidden_layers`, though `glyd fit` on the same files said the level
  loads: the release's `llm_config` lists its 88 layers (`layers_block_type`, `block_configs`) and does not count them, the packer asked for the
  count by its key, and the small random model the GPU job packs wrote the key. The planner, the packer and the loaders now read the count one way
  (the key, else the family's own name for it, else the length of the list of layers; `block_configs` alone gives it too), and the GPU library's
  own packer counts a list as well. A test plans the pack of the release's own config.json and tensor header, as downloaded, at kestrel, linnet
  and wren; the random model of this layout has the release's shape now (no `num_hidden_layers`), so the GPU job packs and loads a config
  without the key.
- `glyd fit` says what the server will do with the experts the GPU does not hold. Where the computer's memory holds the experts and not the
  copies the CPU would compute them from, the server copies each missed expert to the GPU as it is read; `fit` said `the CPU computes the rest`
  of every such plan and gave the computing host's speed. It now takes the server's own decision for the machine it plans (one function, read by
  both) and says `the rest copied to the GPU as they are read`, with no speed until the level has run there (`no estimate`, and why; `--json`:
  `tokens_per_second` null and `"misses": "copied"`), as for a model whose step it has no figure for. On an RTX 4080 SUPER, Nemotron 3.5 Bolt
  was predicted ~60 and ~55 tokens a second at wren and linnet and made 21 to 40. Once a level has run on the machine, `fit` gives what it
  measured, as before.
- The share of expert reads a cache serves is given as the range two records of a release's own reads measured (`about 54% to 59% of expert
  reads`) where the misses are copied, in place of one figure that said more than both (61% where 56% to 58% were measured).
- The ladder's step to experts in the computer's memory says `slower, by how much is not estimated until it has run here` where they are copied,
  in place of a percentage from the computing host's figures (`cost_percent` null in `--json`).
- After such a level has loaded, `fit` no longer gives the speed of the made-up prompt the engine times after a first load as "measured": for a
  plan whose misses are copied that prompt is not timed (on an RTX 4080 SUPER it ran at 63.5 tokens a second after Nemotron 3.5 Bolt's wren
  loaded, where the record's prompts made 24 to 40, and `fit` then said `~63 tokens/s ... measured: 1 replies`). `fit` says `no estimate` until a
  reply of `glyd run` at that level has been timed there; a server's replies are not kept with the plan yet.
- An allocation the GPU has no memory for says its numbers: `cuMemAlloc of 5120 MiB (311 MiB of the GPU's 16376 MiB free): out of memory (2)`
  where every path said `cuMemAlloc: out of memory (2)`.
- The developer tools say in words what they were loading when the GPU runs out of memory, and what they put there: `kindcheck` (the whole model
  at the lossless level), `nhtoy` (every expert without `--expert-cache`) and `nhoffload` (every expert for the pass its cache runs are held to)
  ended in the bare CUDA line on Nemotron 3.5 Bolt's release (99.5 GiB lossless on a 16 GB card).
- `kindcheck CASE --dir MODEL --layers A..B` checks a range of a release's layers against the CPU reference, for a release that does not fit the
  GPU whole: a copy of the release cut to the layers A up to B (their tensors as stored, the embedding, the final norm and the head; config.json's
  lists of a layer each cut to the range) is written under the scratch directory, checked as a model of its own and deleted. The range's layers
  load whole at the lossless level, their experts too: the largest layer of Nemotron 3.5 Bolt (496 experts 2,560 wide) is 4.9 GiB as stored and
  fits a 16 GB card with the embedding and the head (2 GiB); a layer that does not fit the GPU alone is still out of reach (there is no check
  of a subset of a layer's experts). With `--sequence` the range's first layer reads the embedding of the tokens, not the output of the release's
  layers before it. A config that does not list its layers one by one takes a range from 0 only.
  Several ranges may be given in order (`--layers 7..8,84..88`): a family whose loader lays out a kind of layer needs one in the list (a
  Nemotron-H's attention), and a list without one is refused in words.
- A level you name is that level or a refusal, never another. In 0.36.0 `glyd serve MODEL:kestrel --yes` could begin packing wren and
  `MODEL:penguin --yes` linnet, by the memory free at that second: `--yes` took the ladder's step to a lower level with the others. Now a named
  level (`MODEL:LEVEL`, `:penguin` too, or `--lossy`) has no step to another level: `--yes` (or `GLYD_DEGRADE=yes`) takes the steps that level
  asks about (experts in the computer's memory, a shorter context) and nothing else, and where the level does not load the command stops in that
  level's own words and names the first lower level that does (`It loads at the linnet level (4096 tokens of context): glyd run MODEL:linnet`),
  with `--yes` or without. `glyd fit MODEL:LEVEL` prints the same (`"named"` and `"lower"` in `--json`'s `degrade`).
- With no level named, `run`, `serve` and `prepare` choose one as before, and now say which and why: `No level was named: NAME runs at the linnet
  level, the first of its levels that loads on this machine (penguin: ...; kestrel: ...). Name a level to hold it: MODEL:linnet`. A lower level
  is then a step that asks first, as it was.
- The step to experts in the computer's memory asks first at every level where the experts the GPU does not hold are copied in as they are read
  (the computer's memory holds the experts and not the CPU's copies besides): the cost the ladder printed for it is the computing host's, and
  Nemotron 3.5 Bolt's kestrel took the step unasked where its linnet and wren asked.
- The ladder reads `--ctx` as it reads `--context`: `serve MODEL --ctx 4096` no longer prints a step from 32,768 tokens that no one asked for.
- The refusal of a level that loads only with steps says so (`NAME loads at the wren level on this machine only with the steps above, which need
  your word`) where it said the level "does not load at the wren level as asked ...; it loads at wren".
- `glyd prepare` no longer packs a level and then refuses it. In a container with a memory limit, 0.36.0 planned Nemotron 3.5 Bolt's linnet (48.4
  GiB of the computer's memory needed, 50 GiB allowed), packed it in 3m21s, planned again and stopped with `this computer has 43.4 GiB free`: the
  second plan counted what the packer still held of its own working memory against the machine. After a pack is written the process now gives
  its freed memory back to the system, and what it still holds of the packer's is not counted against the plan that follows (`prepare`'s, or the
  load's in `serve` and `run`), so the plan after packing reads the machine as the plan before it did. The memory a control group has free also
  counts the kernel's reclaimable memory for the files read and written (`slab_reclaimable`) with the file cache.
- The layer check's CPU reference of an attention rounds where each family's readers in bf16 and the engine round, for every family and not for
  Granite's dense layout alone. Nothing served changes: the engine's arithmetic is the same, and what moved is what its checks are held to. Until now
  the reference of nineteen builders was the f32 function, and that of four more held the rotary's cos and sin in f32, where transformers
  (`cos.to(dtype)`), vLLM and SGLang (their `cos_sin_cache` in the activations' type) and the engine's table hold bf16 values, and all of them hold
  the query, key and value products, the probabilities and the output in bf16. On small random models the difference stays inside the bound; on a
  release's own tensors it need not (Granite 4.2's did not), and a check that fails on rounding hides a real fault behind it.
  - From the f32 function to the readers' rounding points (`AttnRounding::FlashTable`): Llama's layout (Llama, Mistral, Qwen3 and the families read
    through it: Nanbeige, Alpamayo's text models, Cosmos3-Nano), Domyn Edge, Granite Swash, Mellum, Aion, LFM, MiMo, MiniMax, Flint, Cosmos3-Edge,
    Cohere's Command A+ and North, Kolibri, Beam, Ricursive, Dory, Ergo, Apertus, Unlimited OCR and Step.
  - From f32 cos and sin to bf16 ones, the rest as it was: the Qwen3.5 layout (Qwen3.5 to Qwen3.8, MiniCPM, Intern), Qwen4's experimental layout,
    AliceAI and Muse Glimmer.
  - As they were: Gemma 4 (transformers' eager attention, bf16 scores), Muse Spark (SDPA), Granite's dense layout (already so), and the families
    with no rotary (Inkling, the Nemotron-H layout), where the two are one function.
- On an RTX 4080 SUPER, the layer check on a release's own tensors with 800 real tokens and 4 steps, before and after, no bound changed:
  Qwen3-0.6B passes both ways, its worst attention block 1.66e-2 before and 1.30e-2 after against 2e-2 (24 of its 28 attention blocks nearer).
  Qwen3.5-0.8B's six attention blocks are within the bound both ways (worst 1.13e-2 before, 1.05e-2 after; three nearer, three farther), and its
  check fails both ways on another kind, which this change does not touch: one Gated DeltaNet block's decode steps, 4.04e-2 against 3e-2.
  The whole layer check on the small models passes (1,788 of 1,788 comparisons, the worst attention 1.26e-2 against 2e-2) and so does the whole
  logits check (81 comparisons, 77 held to a reference and 4 pinned, none past its bound).
- Recorded again, with no bound changed: the reference fixtures of 39 small models (every row moved; the bounds, notes and dates are the same), the
  13 saved-pack digests the tiny Qwen3 decoder is held to, the two hashes of the reference's rows that hold it to the same bits on every computer
  (the dense kind's and the Qwen3.5 layout's), and 49 of the 94 recorded descriptions (their kinds' digest alone: no plan and no weight map moved).
  Kolibri's small model is drawn from another seed of the 48 its draw is chosen from: under the readers' rounding the old draw's nearest router
  choice was 7.8e-3 from a tie, inside what the layer check leaves out as near one (1e-2); the new draw's is 1.71e-2. A test holds that no builder
  names an f32 attention, or f32 cos and sin beside a rotary.
- `glyd fit` no longer underpredicts penguin's speed on an RTX 4080 SUPER and the cards of its class. It said 94 tokens a second (85 to 104) for
  granite-4.2-3b at penguin where the run made 121 to 126. No calibration record was of a lossless level, so the share of the memory rate that the
  lossless layout's weights are read at was a default, 0.72 of the packs', on every GPU class; measured, it is the packs' own share on this card. The
  class's records now hold that release's two penguin runs (997 and 6,811 prompt tokens, one user), and `fit` says 122 (110 to 135); a check of the
  plan against the machine has penguin at 122.1 predicted and 122.7 made, 109.3 and 109.6 at 6,811 tokens, and the three lossy levels within 1.8%.
- A run's speed kept on a machine refines later predictions there only where it was measured against the same figures: each kept run names the
  figures it was held to, and one kept by a build with other figures is not counted. Without this the corrected prediction was multiplied by how far
  the old one had been off (on the same card `fit` said 158 tokens a second from runs an earlier build had kept).
- Not changed: prompt speed on this shape is underpredicted (9,061 tokens a second said, 11,036 to 11,307 made at 997 tokens and 9,942 to 10,067 at
  6,811). The three prompt figures cannot hold this shape and gemma-4-12B's at once, so its prompt rates are not among the records.
- Granite's dense layout (Granite 4.2, and Granite Speech's, Granite Docling's and Granite Vision's text models): the CPU reference of its attention
  rounds where the family's readers in bf16 and the engine round. It was the f32 function, and the layer check on granite-4.2-3b's own tensors with
  800 real tokens put five attention blocks' decode steps past the 2e-2 bound (up to 3.39e-2). The decode path was not at fault: the same positions
  run as rows of a prompt of 804 differ from the f32 function by as much (up to 3.3e-2 of their own magnitude), and 2,758 of the prompt's 32,000
  attention rows are past 2e-2 of their own magnitude; a prompt's pass is held to its largest row, and a decode step is a pass of one row. What
  differed is rounding the reference did not have: the query, key and value products, the probabilities and the output in bf16 (with those, one block
  of the five is still past the bound, at 2.77e-2), and the rotary's cos and sin as bf16 values, which transformers (`cos.to(dtype)`), vLLM (its
  `cos_sin_cache`) and the engine's table all hold. With both (`AttnRounding::FlashTable`) the check passes 201 of 201 with no bound changed:
  attention 1.14e-2 on the prompt's rows and 8.21e-3 on the steps, and the other split (804 rows and one step) passes too. The engine's arithmetic is
  unchanged, so what it serves is unchanged. The four small models' reference fixtures are recorded again (every row moved; their bounds are the same).
- `GLYD_KINDCHECK_ROWS` also prints each pass's scale and each row's own largest magnitude, which is how the above was read.
- A 16-bit GGUF file of Granite's dense layout (Granite 4.2: `general.architecture: granite`) now runs. `glyd fit` and `serve` refused the release's own
  file ("GGUF architecture granite: no family the engine runs has this GGUF form"): the table of GGUF architectures had rows for Granite Swash
  (`granite_swa`) alone. The new row turns the file back into the release: Llama's keys and tensors, the query and key rows turned back from
  llama.cpp's rotary order, the head's width the width over the heads (the converter drops `head_dim`), and Granite's four multipliers each read from
  the file's metadata (`attention.scale`, `embedding_scale`, `residual_scale`, `logit_scale`; one the file does not give is the configuration class's).
  On an RTX 4080 SUPER, `granite-4.2-3b-bf16.gguf` at penguin fed the same prompt ids and made the same tokens with the same log-probabilities, byte
  for byte, as the safetensors release on the eight prompts of the record of 2026-12-04 (four completions, four chats through the file's own
  template), and the same again at kestrel, linnet and wren; `fit` plans the file as it plans the release.
- Two released GGUF files' headers are fixtures now (`glyd-engine/tests/fixtures/gguf`: the metadata and the tensor table as the file holds them, a
  vocabulary by its length and digest, no weights), and a test holds each to the recorded header of its release: the config its metadata makes
  describes as the release's does and its tensors are the release's, name for name at their shapes. The round-trip tests alone wrote a file by the
  engine's own idea of the converter, so a real file's architecture key with no row went unseen. The second file is LFM3-1.7B's (`lfm3`), which its row
  read as it stood. `glyd-engine intake FILE.gguf [--record DIR]` prints what a GGUF file is read as, or the refusal, and records its header.

## v0.36.0 — 2026-12-04

- Unlimited OCR's second release: the router of its sparse attention rounds where the family's reader rounds. A router query or key is a bf16 value
  at three points (its product, its normed value after the clamp, and its rotary: the cos and sin, each of the two products and their sum), with
  f32 arithmetic between them; everything made of them after (a block's summary, the scores, the entmax, the priors, their logs and the biases) is
  f32 and rounded nowhere. The CPU reference rounded at none of the three and the GPU's kernel at the product alone. A block whose score lies at
  the edge of the entmax's support has a bias tens of times steeper in the score than a rounding is large, so the two sides could differ on such a
  row by more than the layer check's bound: one row of 804 did on the release's own tensors with rows made at random
  (benchmarks/gpu/rtx4080s-unlimited-ocr-2-2026-12-03). Both now round at the three points and at no other; the small model's fixture is recorded
  again from the reference, and host tests hold each point by hand and a score at the edge on both sides' arithmetic. The family's output changes
  with it: where two tokens are a near tie, the one made can be the other.
- `glyd run`, `serve` and `prepare` at penguin of a release that is read as stored (a release of the described layers' row with routed experts, or with experts stacked in one tensor a layer) say so: `NAME at the penguin level is the release's own files, read as stored: nothing is packed, and every start reads them.` They printed `There is no pre-packed download of NAME at the penguin level: downloading the model and packing it here, once.` and then neither downloaded a model already on the computer nor packed anything. The line before a download now says only `There is no pre-packed download of NAME at the LEVEL level.`, which is true of a release that is then packed here and of one read as stored (which of the two it is stands in the release's tensor headers, not on the computer before the download); a release that is packed is said to be by the packer's own lines (`Packing NAME for this GPU ...`, `Packed in ...`), as before. On a terminal, the status while such a release loads reads `Reading NAME as stored and loading it onto the GPU...`, where it read `Packing NAME ...`.
- The line that says a model is ready names its weights where they are not the figure of the plan's line: `Ready in 14s: NAME on the NVIDIA GeForce RTX 4080 SUPER, 1.5 GiB of weights loaded (the plan counted 1.6 GiB), ...`. The two are two counts, and were printed under the same words: the plan sizes the model's matrices from its description before anything is read, and the ready line has the bytes the engine holds on the GPU once the model is loaded. Where both print the same figure the line is as it was (`3.7 GiB of weights`). Found at the wren level of one release (plan 1.6 GiB, ready 1.5 GiB); nothing about what is loaded has changed.
- A reply ends at the tokenizer's own end token and at the token the model's chat template ends a turn with, as well as at the config's end tokens. Qwen3.5-0.8B, whose `config.json` names `<|endoftext|>` alone, whose release has no `generation_config.json` and whose template ends a turn with `<|im_end|>`, ran two tokens past the end of every chat turn (a line feed and `<|endoftext|>`): the content ended in a line feed and `usage.completion_tokens` was two higher than the reference's. The template's end is found from the template itself, and a mark it also writes inside a turn (Kimi-K3's `<|close|>`) ends nothing.
- A chat message given as parts of text (`"content": [{"type": "text", "text": ...}]`) reaches a chat template that reads parts as those parts, where it was flattened to a string first; a message given as a string stays a string. This is the form transformers' `apply_chat_template` hands a template. Gemma 4's template writes a space after each part of a system message and none after a string, so a system message given as parts is now the 36 token ids transformers and vLLM make of it, where Glyd made the string's 35. A plain string stays the template's own string form (35 ids, as transformers; vLLM hands this template every content as parts, so its ids for a string are the parts' ones). A template that reads strings alone still gets the parts' texts joined by new lines.
- `glyd fit` gives no speed for a model whose decode step its figures do not cover, an attention with a DASH router (Unlimited OCR's second release): "no speed estimate" on the plan's line, "no estimate" at each level, the reason under it, and null in `fit --json`. For baidu/Unlimited-OCR-2 on an RTX 4080 SUPER those figures give 827, 907 and 1,004 tokens a second at kestrel, linnet and wren where 433, 452 and 584 were measured: the figures count a step's bytes read and a floor a layer, and over a third of this model's step is its router picking the blocks to read. A level the model has run at on the GPU shows what that run measured, as for any model, and its runs do not move the band the GPU's other models are predicted in.
- `glyd fit` of a pack given by its own name (a `glyd/NAME-LEVEL` repository, or a packed directory) says that it is a pack and at which level, and plans that level alone, as `glyd run` loads it; another level asked of it is refused in `run`'s words. It planned every level as if the pack were a release, from a parameter count scaled to the pack's smaller files: "Plan: kestrel (23.1 bits)" for a 12B model's wren pack, read as a 3.4B model. `fit --json` has the level as `pack_level`.
- `glyd run`, `serve` and `prepare` at penguin load a release of the described layers' row whose routed experts are a tensor each (Unlimited OCR's two releases, Mellum's, Flint's, Kolibri's, Cohere's with experts): it was packed into the cache and the load then ended with `no tensor ...experts.0.gate_proj.weight and no pack ...`, because this row's loader reads a release's experts at the lossless level from its own tensors and from no save. Such a release is now read as stored at penguin, as the ones with stacked experts are, and nothing is packed. Of these families Mellum was in the last release; the others are new in this one.
- A dense release of that row packed at penguin is found in the cache at the next start: it was packed again at every start, with a line saying the copy was "of a format this glyd does not read".
- The GPU job serves small random models of the row at penguin through `serve`, twice each (`scripts/ci_serve_small.sh`: Granite, both Unlimited OCR releases, Mellum and Cohere with experts; Flint's and Kolibri's are not among them): the checks that load a model's directory themselves do not take this path. `logitsmodel --servable` makes those cases servable, and `kindcheck` takes `--ctx N` and `--chunk N` for a prompt longer than 64 tokens (an attention that reads past its local window).
- Inkling and Inkling 2: a reply's blocks are read. The family writes a turn as blocks under `<|message_model|>`, each closed by `<|end_message|>`: the
  thinking after `<|content_thinking|>`, the answer after `<|content_text|>`, a tool call as
  `NAME<|content_invoke_tool_json|>{"name":"NAME","args":{...}}`. The thinking is `reasoning_content`, the answer is `content`, and each call is a `tool_calls` entry with its arguments
  as the model wrote them, whole and streamed (`/v1/glyd/info`'s `tool_calls.reader` says `inkling`).
- A reply held to a grammar (`response_format`, a JSON schema) begins in a text block the prompt opens, and does not think first.
- `tool_choice: "required"` and a named function are refused in words for this family for now: it writes a call's name before the call's block,
  which a forced call's opening does not write yet. `tool_choice: "auto"` is served.
- Inkling and Inkling 2: the head's rows past `unpadded_vocab_size` (966 of the releases' 201,024) are padding that the family's other readers
  drop. They are never written: their logits are held at a value whose probability is 0, in the CPU reference and on the GPU alike, so no sampler
  picks one and none shows among the log-probabilities. A description says the range (`Head::masked`); a size of 0 or past the vocabulary is
  refused. Inkling 2 Mini's head is padded the same way and masked the same way. The small models have a padded head, and on a GPU they pass the
  logits check with it (CI's GPU job).
- A looped model that another layout is given is refused by its loop before its masked head is named.
- A key a config of one of the new families leaves unsaid is the family's own class's value where the engines that serve the family take it, and
  is refused in words where the family's readers disagree. No released config is read differently.
  - LongCat-Flash: `rope_theta` 10,000,000 and `zero_expert_num` 256.
  - Alpamayo 2 Super: `rope_theta` 500,000 and `head_dim` 128. Alpamayo 2 Edge and Cosmos3-Edge: `head_dim` 128 where unsaid, hidden / heads
    where null.
  - Inkling: with `dense_intermediate_size` and no `intermediate_size`, experts 24,576 wide.
  - Hunyuan: `swiglu_limit` 10 on the routed experts, the default of every reader of the family.
  - dots3.note refuses `use_dsa: false` beside layers named `indexed_attention`, a `rope_parameters` not keyed by layer type, a `rope_scaling`, and
    two keys of the shared experts' width that disagree.
  - Ricursive requires `hidden_size`, `num_hidden_layers`, `num_attention_heads` and `intermediate_size`, and refuses a `sliding_window` of 0.
  - Nanbeige requires `num_loops` and `rope_theta`, and refuses `attention_bias: true`.
- A config that leaves a key out is read as the family's own config class reads it, where the reference engines run that default, and is refused
  in words where they differ or have none. No released config is read differently. What changed for a config written by hand:
  - GLM-5.3-Flash: an absent `routed_scaling_factor` is 2.5 (was 1.0) and an absent `swiglu_limit` 10 (was no clamp); with no `layer_types` and no
    list of layers in `linear_attn_config` the delta attention is on every layer but each fourth (was the latent attention on every layer).
  - GLM-5 and GLM-5.3: an absent `routed_scaling_factor` is 2.5 (was 1.0).
  - DeepSeek-V4.1: a config with no `routed_scaling_factor` or no `swiglu_limit` is refused (was 1.0 and no clamp).
  - Qwen2 and Qwen3: no layer is windowed where `use_sliding_window` is false, whatever `layer_types` says; with it true, a config with no
    `sliding_window`, or with neither `max_window_layers` nor `layer_types`, is refused. An absent `num_key_value_heads` is 32, a null one the
    heads' count; Qwen3's absent `head_dim` is 128.
  - Mistral: a config with no `sliding_window` key is refused (say null for no window); an absent `num_key_value_heads` is 8.
  - Granite Swash, dense: an absent `num_key_value_heads` is 4, a null one the heads' count.
  - Nemotron-H: an absent `head_dim` is 128; a `norm_eps` other than 1e-5 with no `layer_norm_epsilon` is refused.
  - Mellum and Aion: a null `num_key_value_heads` is refused.
- A Gemma 4 config saved again by a newer transformers, which writes `per_layer_config` in place of `global_head_dim` and
  `num_global_key_value_heads`, loads: the family's reader took it for heads of 256 / 256 and refused it.
- A Gemma 4 config with neither key has global heads of 512, as its config class does (was the sliding layers' head).
- A Gemma 4 config whose `layer_types` does not end in a full attention is refused in words: transformers runs the last layer as a full attention
  whatever the list says.
- The CPU reference multiplies an embedding by its factor rounded to bf16, as the model and the GPU do (Gemma's sqrt(hidden): 62.0 for a width of
  3,840, where it kept 61.97). The engine's output does not move; the reference it is checked against does, for a width whose root is not exact in bf16.
- Keys on whose default no reader of a family agrees are refused where a config leaves them out, in words; every release says them:
  - AliceAI: `head_dim` and `partial_rotary_factor` (the family's reader takes hidden / heads and the whole head).
  - ERNIE 5.5: `compress_rope_theta` and `first_k_dense_replace`; its reader stops on a config without them.
  - Beam: a `rope_parameters` that leaves a layer type out (null says no rotary for the type).
  - Cohere (`cohere2_moe`): a null `sliding_window` (its class runs such layers with no window).
- Kimi's delta attention's output norm is described at the config's `rms_norm_eps`, as the release's own model file builds it and as the GPU already
  ran it; the description and the CPU reference held 1e-5 whatever the config said. The release's is 1e-5, so nothing it computes moves.
- Kimi's latent attention norms its two latents at 1e-6 because the release's own model file builds them with the norm class's default, not with
  `rms_norm_eps`; the value is now one named constant with that reason beside it, and a test holds it on a config whose `rms_norm_eps` differs.
- A Ling config whose quantization block says `routed_experts_quant_method` (MXFP4 routed experts) or `scale_fmt` (FP8 scales stored as a byte's
  power of two) is refused by name, and is not taken for the FP8 of Ling-3.2-air. The release says neither and loads.
- A MiniMax M3 checkpoint's FP8 scales are read under either name the format's exports give them, `X.weight_scale_inv` or `X.weight_scale`: the
  tensor and its arithmetic are the same under both.
- A Llama, Mistral or Qwen3 config with `attention_bias` true has its attention's output bias (`o_proj.bias`) named in its description beside the
  biases of q, k and v: those classes put one there too, and it was left unread. Such a model still does not run (the engine refuses biases in
  the attention, in the same words as before); the CPU reference computes it. Qwen2's own form, a bias on q, k and v alone, is as it was.
- A DeepSeek-V4.1 config whose quantization block says its Engram tables are not FP8 with a power-of-two scale a block of 32 (`engram_embed_quant`
  "mxfp4" and the keys beside it) is refused by name; those keys were dropped unread.
- Nemotron 3.5 Bolt's layout is taken by the Nemotron-H path: `glyd fit` and `glyd run` take `nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-BF16` (the omni
  wrapper over a puzzle text model, `nemotron_h_puzzle`) at penguin, kestrel, linnet and wren, each mixture-of-experts layer by its own count of
  experts, their width and how many a token takes, as its `block_configs` say a layer. Before, it was refused in words. The family's reader holds
  those three numbers a layer (the latent, the shared expert and the router's scale are the model's), and the loader's packs, a layer's router and the
  developer checks read them a layer. On a GPU its small model below passes its checks (an RTX 4080 SUPER, and the L4 of CI's GPU job); no release of it has been loaded on a GPU.
- The expert cache is planned a layer by its own experts where a model's layers differ: a place of a layer is an expert of that layer's bytes, a layer
  of no more experts than the cache has places holds them all on the GPU, the GPU's bytes are counted a layer, and every expert's bytes are their sum.
  A model whose layers are all alike is planned and saved as before, to the byte. In a plan's JSON `experts_per_layer` is then the most a layer has.
- The hummingbird level is refused in words for a model whose layers of experts are not all alike: its packer's export, its directory's index and its
  places hold one count and one width for every layer.
- A recorded header (`glyd-engine intake REPO --record DIR`) holds a group of tensors for each count of experts where a model's layers do not all have
  the same count; before, one group held the most, and gave a layer of fewer experts tensors it does not have. Headers recorded before read the same.
  Bolt's header is a fixture: 28,725 tensors, 139.5 GiB, every tensor its description reads there at its shape, the tower and its projector left by
  name.
- `glyd fit` sizes Bolt from its header as the text model it runs (74.0 billion parameters, 9.6 billion of them read a token): 99.3 GiB at penguin,
  56.4 GiB at kestrel, 47.7 GiB at linnet and 41.0 GiB at wren. An H100 or an A100 of 80 GB holds kestrel, linnet and wren whole over 32,768 tokens;
  eight H100s hold penguin in eight stages, and a DGX Spark holds it whole. An RTX A6000 holds wren whole and runs kestrel and linnet with 279 and 372
  places a layer; an RTX 4090 runs linnet and wren with 126 and 144 places a layer and an RTX 4080 SUPER with 61 and 65, their experts in the
  computer's memory (42.4 and 34.7 GiB), where the preset has that much free. The parameters a token reads are counted a layer, each layer's own count
  a token of its own experts.
- A small puzzle model under the omni wrapper (layers of 16, 24 and 12 experts, 1,856 and 1,280 wide, 6, 4 and 5 a token, Mamba-2 and attention layers
  between) is a case of the logits checks, of `levelcheck` at kestrel, linnet and wren and of `kindcheck` (`nemotron-puzzle`), its fixture the CPU
  reference's; `glyd-engine nhrandom OUT --puzzle` makes it, and the GPU job runs `nhtoy` and `nhoffload` (the expert cache at 3, 8 and 14 places a
  layer) on it. The case is held on its routers' choices, as the other cases with free routers are: its reference leaves choices within 1e-3 of the
  next expert, which a bf16 engine takes either way (an L4 and an RTX 4080 SUPER each did, a row 2e-3 and 8e-3 of KL from the reference's own
  choices), and the engine is within the kind's bound of the reference taking the engine's choices, each of them the reference router's own on the
  engine's input. Its kestrel threshold from penguin is its own (KL mean 6.5e-3, max 4e-2), since a lossy level takes some of those choices another
  way than penguin does.
- One set of network rules for every program of the repository: the proxy, certificate and offline rules of the engine are `glyd-net/src/net.rs`, which Starlings asks through as a crate of the workspace (`glyd-net`, which is not published) and `glyd-store` carries a copy of (`glyd-store` is published to crates.io and takes nothing new from there), and tests hold the copy equal and read every crate's sources so that none builds an HTTP client of its own. The guide's page on proxies and company certificates covers S3 stores and clusters.
- `glyd-store`'s S3 client follows the same network rules as the engine: the proxy the environment names for the store's address (`HTTPS_PROXY`, `HTTP_PROXY`, `ALL_PROXY`, `NO_PROXY` with hosts, blocks of addresses and `*`), and the system's certificate store with the files `SSL_CERT_FILE`, `SSL_CERT_DIR`, `REQUESTS_CA_BUNDLE` and `CURL_CA_BUNDLE` name beside the built-in authorities. Signed requests pass a proxy unchanged (the signature covers the store's host and path); a store on this computer and the instance metadata services are asked directly; a certificate of an authority that is not trusted and a proxy that asks for a password are said in words, and no message holds the secret key, the access key or a proxy's password.
- Starlings' `model resolve` and `model fetch` reach the model provider through the proxy the environment names and trust a company's certificate authority (the same variables as the engine), still https only and to its own list of hosts; with `GLYD_OFFLINE=1` or `HF_HUB_OFFLINE=1` they are refused with the variable's name. A cluster's own traffic is unchanged and is never a proxy's: machine to machine is Starlings' mutual TLS, and requests to the cluster's endpoint and to an engine on the same machine go direct.
- A chat template that asks `tojson` for an indent past 64 spaces a level is refused in words. A template is one of a model's files, and one that asked for
  millions of spaces a level took the memory of the server at the first nested value it wrote; the `chat_template` fuzz target found it.
- Hy4's first release (`hy_v4`, and under its vision-language wrapper `hy_v4_vl`: Hy4-preview) is described: Hunyuan's
  latent attention with a sink a head on four streams that do not mix, a dense MLP in the first layer and sigmoid-routed experts in the others, with
  no norm after a block and no latent around the experts. Its indexer is a new option of the indexer kind: a key a token and queries from the query
  latent, each with its trailing `qk_rope_head_dim` channels turned, where the kind turned a head's first channels; the best `index_topk` tokens are
  kept, and a layer whose `indexer_types` entry is "shared" holds no indexer and takes the picks of the last "full" layer before it. Every tensor of
  the release is read but its draft layer's (`model.mtp_layers.`, which holds the same indexer and which no reader runs), and every shape is the
  checkpoint's. The CPU reference computes it, and a small model of it has a reference fixture (`hy4`).
- The family's readers norm the indexer's keys at two epsilons, transformers at `rms_norm_eps` and vLLM at 1e-6. The description holds
  transformers', and where the config's epsilon is not 1e-6 (the release's is 1e-5) it names the other: the two read the same while the indexer keeps
  every key, the first `index_topk` positions (2,048 in the release), and the CPU reference refuses a position past them in words. A config whose
  epsilon is 1e-6 has no such bound.
- The executor runs it at penguin (`glyd run`, `glyd serve`): the lowering of the latent attention on streams that do not mix takes its indexer. The
  indexer's rotary turns the trailing channels of each query head and of each key by the launches that turned a head's first, at the channels'
  offset (no kernel changed); a layer whose indexer is shared holds none and attends to the picks of the last layer with one of its own, which a
  split of the layers over GPUs keeps in its stage (a cut between them is refused in words). The draft layer stays left by name.
- Where the two epsilons differ, the model runs within the positions where its indexer keeps every key and no further: the lowering makes its tables
  for those positions, the loader refuses a longer context in the words of the two epsilons, and `glyd fit` plans within them and says so (the
  release: 2,048 tokens of context).
- A GPU ran it (an RTX 4080 SUPER, the small model, whose epsilon is 1e-6 and whose indexers keep 12 tokens, so that they pick): `kindcheck` holds
  each block to the CPU reference (the latent attentions within 8.8e-3 of the reference's largest value under a bound of 2e-2, the indexers' picks the
  reference's on every row of the same input, on the layers with an indexer and those that take another's); `logitscheck` holds its logits to the
  reference's fixture on the engine's own choices; `usercheck` at four sequences gives each reply as alone, token for token. The release itself has
  not been run, nor a position past its bound.
- A config of this type that sets a key of Hy4 Flash's own (the compressed indexer, the sliding layers, the n-gram memory, the drafter, the norms
  after a block) is refused by that key. The wrapper `hy_v4_vl` is read by the same builder; no release of it has been read against it.
- LongCat-Flash-Lite (`LongcatFlashNgramForCausalLM`, whose config names no model type) is described: LongCat-Flash's layers after its hashed
  n-gram embedding, a new part of the embedding kind. For each order of 2 up to `emb_neighbor_num` there are `emb_split_num` tables, table i of
  `ngram_vocab_size_ratio` times the vocabulary plus 2 i + 1 rows, each row a part of the hidden width with a projection of its own; a token reads
  one row of each table from itself and the tokens before it (the sum of the tokens times powers of the vocabulary, mod the table's rows), the walk
  back ending before an earlier end token, and the embedding is the mean of the word row and the projected rows. The release's 12 tables (about
  63 GB) are held on the host by the description. Every tensor of the release is read but its draft layer's, and every shape is the checkpoint's.
  The CPU reference computes it, and a small model of it has a reference fixture (`longcat-lite`).
- The executor runs it at penguin (`glyd run`, `glyd serve`, on one GPU or its layers cut over several): the lowering of the latent attention on plain
  residuals begins the first layer with the embedding's own operations, before the first norm. The host gathers each pass's rows of the tables (the
  reference's hash, the sum mod a table's rows, from the pass's tokens and the sequence's last tokens, a state on the GPU), the GPU multiplies each
  table's row by its projection and adds it to the token's row, each add rounded to bf16, and scales the sum by 1 over the terms: operations the
  executor had, in a prompt's pass, a step of several sequences' rows and a step's graph alike. The tables are never on the GPU (a placement that
  asks for them there is refused in words: the kernels' hash is the n-gram blocks'), and the planner counts them in the computer's memory. Orders up
  to 9 (the release's is 4, the small model's 5).
- A GPU ran it (an RTX 4080 SUPER, the small model): `kindcheck` holds the embedding to the CPU reference (the embedding into the first block, 1.2e-2 of
  the reference's largest value under a bound of 2e-2) with every block of its layers; `logitscheck` holds its logits to the reference's fixture (KL
  mean 2.1e-6, max 3.8e-6); `usercheck` at four sequences gives each reply as alone, logit for logit, graphs on or off. The release itself has not
  been run: its tables take about 63 GB of the computer's memory, and no machine here held it.
- Where its readers differ: a token that is the end token reads its own n-grams in SGLang's kernel and unsloth's reader, which the description
  follows, and row 0 of every table in vLLM's kernel; mlx-lm's reader does not end the walk at an end token at all.
- LongCat-Flash-Lite-Sparse (`LongcatCausalLM`) is refused by name, by what it adds to Flash-Lite: an indexer on each layer's first attention that
  none of its readers computes (they load its tensors and attend to every key), and its own names for the n-gram keys and tensors (`oe_*`).
- Cosmos3-Nano's release (`cosmos3_omni`) runs as its text model alone, a family of the described layers: Qwen3-VL's layers (queries and keys
  normed a head, the gated MLP, M-RoPE turned as a text's one position) in the release's unified checkpoint, its attention's products and norms
  under diffusers' names, at penguin, kestrel, linnet and wren. The vision encoder and the diffusion generator's tensors are left by name, and an
  image is refused, as for any model with no tower loaded.
- A small random model of the layout in the release's folders is a case of the logits checks (`cosmos-nano`) and of kindcheck. On a GPU its small model passes the logits check and `kindcheck` (CI's GPU job); no release of it has been loaded on a GPU.
- LFM3-VL's release (`lfm3_vl`, LiquidAI/LFM3-VL-2B) runs as its text model alone, a family of the described layers: the LFM layout under the
  wrapper's names (`model.language_model.`), at penguin, kestrel, linnet and wren. The vision tower and its projector are left by name, and an
  image is refused, as for any model with no tower loaded.
- A small random model of the layout under the wrapper's names is a case of the logits checks (`lfm3-vl`) and of kindcheck. On a GPU its small model passes the logits check and `kindcheck` (CI's GPU job); no release of it has been loaded on a GPU.
- Nemotron 3.5 Super-VL's release (`nemotron_h_omni` over a `nemotron_h` text model) is read as its text model alone: the Nemotron-H row takes it,
  its config from `llm_config` (the key the release uses for `text_config`), its layers counted from their list of types, its tensors under
  `language_model.`. `glyd fit` and `glyd run` take it at the levels Nemotron-H has. The RADIO vision tower, the norm of its features, its
  projector and the text model's draft head are left by name: an image is refused, as for any model with no tower loaded. A release of the wrapper
  with an audio encoder is refused in words.
- No GPU has loaded a Super-VL checkpoint. Its layers are Nemotron-H's, which the GPU job checks; a small model under the same wrapper with a puzzle
  text model (Bolt's layout, `nemotron-puzzle`) passes its checks there; and Super-VL's own names are held to the release's recorded header by tests.
- NeoMME (`neomme`) is refused in words that say what it is: an encoder whose layers read the tokens after a token as well as those before it,
  with heads that fill masked tokens or return vectors to retrieve by, and no model that writes text. The words also name the parts of its layers
  no layer kind holds. Nothing of it is computed, and no GPU has run it.
- `glyd-engine promptlpcheck CASE` (development): a random model's prompt read for its log-probabilities through the scheduler (`prompt_logprobs`), each held to the
  engine's own row, the rows to the CPU reference of the layer kinds within the kind's bound, and a second run of the text to the same bits; a step of the GPU job for
  Gemma 4, the Qwen3.5 layout and the plain dense kind. On the RTX 4080 SUPER: KL at most 2.9e-5 of a bound of 2.5e-4
  (`benchmarks/gpu/rtx4080s-prompt-logprobs-2026-12-02`).
- Step5 (`step5_vl`, and its text model `step5` alone: Step-5-Preview) is a family of the described layers, its text model alone: `glyd fit` and
  `run` take the release at penguin. 92 layers, three sliding then one full, every attention grouped-query with its queries and keys normed a head
  and a gate of a value a head, the sliding layers over a window with their own head count, a rotary a layer type; a dense MLP in the first three
  layers and the last, sigmoid-routed experts with a choice bias beside a shared expert in the others, every SwiGLU held to its limit on the
  activated gate. Its vision encoder, its projector, a vector a full layer that the family's reader loads and never reads, and its three draft
  layers are left by name: it reads no images.
- A new form of the indexer kind, the indexer over closed regions (`IndexForm::Regions`), written from vLLM's two readers of the family: index
  queries, one key a token, a gate a channel of that key and a weight an index head, four products of the layer's input; the queries RMS-normed and
  the key LayerNormed, their first channels turned by a rotary of the layer's theta over those channels alone; a closed region of positions one key,
  its tokens' keys weighed a channel by the softmax of their gates; each key-value head's group of index heads keeping the best regions by the sum of
  its heads' weighted ReLU scores (equal scores the earlier region), and the query's own region whatever it scores. While a query's closed regions
  number no more than it keeps (4,104 positions as released: 512 regions and the query's own, of 8) the layer is the attention over every key.
- The indexer rounds as the model does. The release's own code computes the scores on rounded values and says so: the rounding "is part of the
  semantics and not an optimization we can decline". As the release's `inference/kernel.py` has it: the index products, the norms' weights, each
  normed value, the rotary's cos and sin and each turned value are bf16; a region's summary is computed in fp32 (every gate less the region's
  largest, a channel with no weight left 0), rounded to bf16 and that to FP8 (E4M3, no scale; to nearest, ties to even, held to 448), and held so;
  a query is scored as its E4M3 value; a score is fp32 (products of E4M3 values, the ReLU, the head's weight, the sum over a group's heads) and is
  not rounded. The key's LayerNorm takes its variance as the release does (the mean square less the mean's square). The kind's text says what is
  rounded where, and what is not the release's: the order of an fp32 sum its file leaves to its compiler, and a value past FP8's range, which the
  release does not hold to 448 and Glyd does (no normed value is that large unless a norm's weight is near thirty).
- Step5's full layers run their sparse attention on the GPU at any length: each full layer's indexer runs by that rule, and the attention reads
  the masks of the regions kept, as it reads the block-max indexer's. Three new kernels (`qx_rg_prep`, `qx_rg_sum`, `qx_rg_pick`: the queries, keys
  and gates; a region's summary; the pick); the attention kernels are unchanged. `glyd fit` and `run` plan Step-5-Preview at its own longest
  context (1,048,576 tokens).
- A token's key and gate and a region's summary are held beside a full layer's keys and values and are counted: 1,664 bytes a token a full layer
  as released (a key of 256 in fp32, its gate in bf16, a summary of 256 in fp32 over 8 positions; the values they hold are bf16's and E4M3's).
  These rings are paged, kept, shared and found by name as the keys and values are: a region's summary lies in the block of its own positions.
- What does not run such a layer says so in words: every lowering but the dense one; a full layer with a window, sinks or another layer's keys beside
  its indexer, a rotary whose frequencies a scaling changes, index heads that are no multiple of 32 or regions whose positions do not divide a
  block of 16. As with the block-max indexer, the masks are the bf16 attention kernels' alone: such a layer's keys and values are not held in 12-bit
  pages, and a draft model's verifying pass refuses a model with one.
- A layer's routed experts held as stacks that are the parts of each expert's matrix (the release's `moe.gate_proj.weight` and `moe.up_proj.weight`,
  each [experts, rows, cols]) are one role of a description: each expert's rows of the one, then of the other. The CPU reference and the experts'
  loader read them so, by their ranges of the files. A release of these layers in bf16 is planned and loads, and its lossy levels come through the
  stacked-experts saves, a pack an expert: a save of the small model at kestrel, linnet and wren loads as its source does.
- Step-5-Preview's routed experts load as released at penguin. In 85 of its 88 layers of experts they are three stacks a layer in FP8 (E4M3) with an
  fp32 scale a block of 128 x 128 of each expert's matrix; a weight there is its code times a scale that bf16 does not hold exactly, so the stacks are
  never decoded to bf16. The experts' FP8 holding, which read a tensor an expert, reads an expert's rows of each stack and its rows of the stack's
  scales by their ranges of the files (the gate's and the up's stacks one role), and holds the bytes bit for bit with the scales in the product,
  beside the bf16 shared expert, the sigmoid router with its choice bias and the limit on the activated gate. No kernel changed for it: the FP8
  experts' path already ran each of these. The products take exact activations, as the engine's other FP8 matrices do. The layers the release
  keeps in bf16 load as bf16.
- A block level of such stacks (kestrel, linnet, wren) is refused in words by `fit`, `run`, the loader and a save: the bf16 nearest each weight is
  not the release's weight, and no save of these stacks is made yet.
- `glyd fit` sizes those stacks as stored: the FP8 format's share of their bytes and their scales, not bf16 matrices. Step-5-Preview's weights at
  penguin are 554.3 GB (a bf16 sizing gives 808.3); at 4,096 tokens of context it takes about 519.2 GiB of GPU memory, which no preset machine
  holds (a laptop's RTX 4060, an RTX 4080 SUPER, an RTX 4090, an L4, an H100), and `fit` says so.
- The CPU reference computes the model at any length and is held by tests written by hand: a region's summary, a group's choice, a layer against
  its parts (bit for bit the attention over the keys each key-value head's group kept); the rounding of a summary, a query and a score (ties, the
  largest value, the smallest); and that on 512 tokens the regions kept are not the ones f32 keeps (16 of 64 queries, 13 of them where the f32
  scores are more than a hundredth of the best apart). It reads a stack of experts in FP8 with its block scales, each expert with its own grid: a
  weight is the fp32 nearest its code's value times its scale, rounded once (the product is not exact in fp32 where the scale is no power of two;
  a test holds it to the exact product's rounding), and no bf16 of it.
- Three small random models are cases of the logits checks and of `kindcheck`, their fixtures the CPU reference's: `step5` (its index heads keep
  every region at the case's length), `step5-released` (one sparse layer's stacks FP8 with block scales, the other's bf16, as the release mixes
  them; held on its routers' choices) and `step5-sparse` (2 closed regions of 4 positions kept beside the query's own, so that every key-value
  head leaves whole regions out from the thirteenth token on; a host test holds that its reference leaves regions out and that the same model
  attending to every key is ten times past the fixture's bound).
- An RTX 4080 SUPER ran the three cases: `logitscheck` and `kindcheck` pass (on `step5-sparse` the engine held to the reference on the engine's own
  choices, each pick apart judged by the reference's rule on the engine's own index queries, weights and summaries: every one the reference's
  choice there), and `usercheck step5-sparse --users 4` and `keepcheck step5-sparse` (also with the host tier) pass. With the E4M3 rounding left
  out of the kernels alone both checks fail on `step5-sparse` (36 picks 1e-2 or more from the reference's rule on the engine's own inputs; two
  attention layers past their bound), and a deliberate fault in the pick (the region after the chosen one kept) fails both. CI's GPU job runs the
  three cases' logits check and `kindcheck`. No GPU has loaded Step-5-Preview.
- Gemma 4's tool calls are held by a grammar, at every `--tool-strict` level the other families have. Gemma 4 writes a call in a syntax of its own that is not
  JSON (`<|tool_call>call:NAME{key:<|"|>text<|"|>,count:3}<tool_call|>`), so the server writes the tool's JSON schema in that syntax: a forced call (`tool_choice`
  a function or `required`) is held from the opening the prompt ends with, a call the model makes itself from its `<|tool_call>` mark (at `all`, or where a tool
  says `"strict": true`), and at `function` the envelope alone. Held: `type`, `nullable`, `enum`, `const`, `properties` and `required` (the keys in the order
  Gemma 4's template writes them), `additionalProperties`, `items`, `prefixItems`, `minItems`, `maxItems`, a number's bounds and `multipleOf`, `anyOf`, `oneOf` of
  distinct types, and `$ref` into the tool's own parameters. Before, a Gemma 4 call was opened by the prompt and its arguments were the model's own.
- A request whose Gemma 4 call would be held to a schema the syntax cannot hold is refused, 400, with the tool, the keyword and where it is: `pattern`,
  `minLength` above 0, `maxLength`, `uniqueItems`, `contains`, `patternProperties`, `propertyNames`, `minProperties`, `maxProperties`, `not`, `if`, `allOf` of
  several schemas, `additionalProperties` beside listed `properties`, a schema nested more than 64 deep. Such a request was served unheld before; `--tool-strict
  off` serves it unheld still. `format` holds nothing, as in JSON Schema.
- `/v1/glyd/info` says `tool_calls.forced: "grammar"` for Gemma 4.
- Checked on the test engine with Gemma 4's own chat template and a test tokenizer that has its marks as special tokens, and by calls written at random and
  random walks through the grammar read back by Gemma 4's reader. Not run with a loaded Gemma 4 model or its own tokenizer.
- Unlimited OCR (`unlimited_ocr`) is described, its text model alone, and joins the described layers: `glyd fit`, `run` and `serve` take it by the
  dense loader. Its layers are plain multi-head attention with the rotary over the whole head, a dense MLP in the first layer and softmax-routed experts
  beside shared ones in the others. Its vision encoders (SAM and CLIP), its projector and the two vectors an image's rows and views end with are left
  by name: it reads no images, and a prompt with one is refused.
- A new option of the attention kind, a window that keeps the prompt (the family's reference sliding window): a token of the prompt attends to every
  token before it, and a token the model writes attends to the whole prompt and to its last positions, its own among them; the keys between are
  masked. The CPU reference computes it from the sequence's prompt length. On the executor it is the attention over the whole context reading a mask a
  row, which a small kernel writes from the row's position, its sequence's prompt length and the window; the scheduler tells the step each
  sequence's prompt length as it takes a slot (the whole prompt, also where its log-probabilities are read a step each). Such a model's passes run
  eager, with no captured graph, its keys and values in bf16 rings, on one GPU with no draft model; any other lowering refuses the option by name.
- A model whose attention's window keeps the prompt, either release of the family, keeps no finished sequence in its slot and finds no start in
  its cache: each request runs its prompt whole. A token the model wrote read the prompt and its last positions alone, which is not what the same
  token reads as part of a later request's prompt, so a conversation's next turn that went on from the first turn's keys and values would not
  give the reply the same prompt gives alone. `keepcheck` says so for such a case.
- A small random model of the layout is a case of the logits checks (recorded on the CPU reference) and of `kindcheck` (`unlimited-ocr`). On a
  GPU it passes both and is served at penguin through `serve` (CI's GPU job); the first release itself has not been loaded on a GPU.
- A repo that holds its checkpoint twice at its top (`model.safetensors` beside the numbered shards their index names, as this release does) is read
  once: the shards are read and the other copy is left, in a download too.
- Unlimited OCR's second release (`unlimited-ocr`) is described, its text model alone: the first release's layers, each attention DASH sparse
  attention. `glyd fit`, `run` and `serve` take it by the dense loader, at penguin, kestrel, linnet and wren, for a prompt of text. Its vision encoders, its projector and the two
  vectors are left by name, as the first release's are, and with them the tensors of an earlier indexer that the family's readers drop beside the
  router.
- A new form of the indexer kind, DASH's router (`IndexForm::Dash`), written from the family's two readers: a query and a key a token from products of
  their own, normed by one plus a weight and turned by the attention's rotary; a block's summary the mean of its keys weighed by a learned vector; of
  the remote blocks' scores the 16 best take a 1.5-entmax prior, the best of those are read, each key with a bias of its block's log prior, in one
  softmax with the keys of the local window. The window that keeps the prompt is the local one: a token the model writes is read through its window
  alone, and only the prompt's keys are remote (one reader's default, which the release's own window keys say; the other reads written keys remotely
  too). Where the two readers default a setting differently the config must say it, and the entmax is over the 16 best blocks as one reader fixes it
  (the other takes it over every candidate: the same priors while no more than 16 blocks take part).
- Only a prompt of text is computed: every token is then in page 0, its position the sequence's, and the rotary's page pairs do not turn. That is
  what one of the family's readers computes for such a prompt, with a warning that it is not the training's layout; the other refuses it. The page
  coordinates of a prompt with images come with the vision towers; an image is refused until then.
- The CPU reference computes all of it and is held by tests written by hand (the entmax, a block's summary, a row's keys and biases, the rotary, the
  attention against its parts). A small random model of the layout is a case of the logits checks and of `kindcheck`, its fixture the CPU
  reference's: on its fixed tokens every layer's router leaves remote blocks out and reads others with biases that are not 0, which a host test
  holds.
- On the executor the dense lowering runs the kind (kernels/qwen4x.cu and kernels/attn.cu), rounded where the reference rounds
  (`dash-router-rounding.md`): the router's query and each token's key, normed, held to the clamp and turned by the attention's rotary, the key into a ring; a
  block's summary, made once by the row that closes the block, into another; the pick, which scores the remote blocks, takes the 16 best, gives them
  their entmax priors and reads the best of those, writing a mask of the keys the row reads (its local window's and the read blocks' keys of the
  prompt) and a bias a block; and the attention over the masks, a key behind the window taking its block's bias before the softmax. The rotary is a
  table of its own frequencies: the pairs that turn by position, the page's pair left as it is. The block a prompt ends in is summarised by the
  pick, of its prompt's keys alone, so a summary in the cache does not depend on where a prompt ends and the rings are paged, kept, shared and found
  by name as the keys and values are.
- What does not run it says so in words: every lowering but the dense one; a router that is not one head a head wide, blocks that neither divide a
  page's 16 positions nor are a multiple of them (64 at most), more than 32 blocks under the entmax, a window that is not the local one keeping
  the prompt, sinks, relative logits, a soft-cap or a rotary with a scaling beside it, a model with a vision tower. As with the first release's
  window, the pick is told each sequence's prompt length when a pass is launched: such a model captures no graph, runs on one GPU with no draft
  model, and its keys and values are not held in 12-bit pages. An image is refused: the model reads none.
- The small model on a GPU. An RTX 4080 SUPER ran it: `logitscheck` holds the engine to the reference on the engine's own choices (each of the
  router's choices apart judged by the reference's router on the engine's own router queries and keys: every one the reference's choice there),
  `kindcheck` holds each layer, and `usercheck` four sequences at once, prompts in one pass or one a pass. The same model with blocks of 32
  positions (a summary in its block's last 16 rows, as the release's; one remote block read of two, so no bias there) passes `kindcheck` too, and
  so does a prompt that ends inside a block. A deliberate fault in the pick (the worst blocks taken) and one in the bias (none written) each fail
  both checks. CI's GPU job runs its logits check and `kindcheck` and serves it at penguin through `serve`.
- The release on a GPU. baidu/Unlimited-OCR-2 ran on an RTX 4080 SUPER, prompts of text alone
  (benchmarks/gpu/rtx4080s-real-models-vs-vllm-2026-12-03). `glyd fit` plans it at every level there (penguin 3.7 GiB of weights, 7.8 GiB in all at
  32,768 tokens of context) and at penguin on every preset GPU, over 32,768 positions (30,052 on an 8 GB card). Kestrel, linnet and wren load
  and serve, 27 timed requests and none refused: 433, 452 and 584 tokens a second after a prompt of 213 tokens (wren's reply ended at 58 tokens),
  352, 364 and 377 after 2,250 tokens, and 222, 227 and 232 after 10,124. The three levels part from each other within the first nine tokens on
  every prompt. The layer check on the release's own tensors takes a prompt of at most 64 tokens there, inside the local window, so it reads no
  remote block; it passed in two of its three runs (with 48 random tokens it failed: 4 of the 52 rows of one layer's experts past the bound near
  a tie, more than the check allows). At penguin that record's load failed, a fault fixed since (the entry on penguin of
  releases whose experts are a tensor each). A later record (benchmarks/gpu/rtx4080s-unlimited-ocr-2-2026-12-03, four users of 32,768 tokens
  each) holds the release at penguin and at the three lossy levels: ready at penguin in 12.2 s on the first start with nothing packed, 398 to
  407, 302 to 303 and 202 tokens a second after prompts of 213, 2,250 and 10,124 tokens, the same 64 tokens in every run of a level, and GPU
  memory within 2% under the plan's sum. There the layer check on the release's tensors takes a longer context: with 800 real tokens and 21
  remote blocks, 61 of 61 comparisons within bounds; with 800 random rows, one row of 804 in the second layer's attention was past its bound in
  that record, where a block's score sits at the edge of the entmax's support and the engine rounded the router's products where the CPU
  reference did not; with the router rounded on both sides as the family's reader rounds (the entry on the router's rounding), that run is 61
  of 61, by a later run by hand that no record holds. No reference engine at hand reads
  the release (vLLM 0.30.0 with transformers 5.18.0 ends on its config), so its output is held to nothing outside Glyd.
- Downloads trust the operating system's certificate store (the Windows store, the macOS keychain, a Linux distribution's bundle) beside the built-in authorities, and every certificate of the files and folders that `SSL_CERT_FILE`, `SSL_CERT_DIR`, `REQUESTS_CA_BUNDLE` and `CURL_CA_BUNDLE` name: a company's own authority, as a proxy that inspects TLS signs with, needs no more than the variable curl and the Hub's tools already read (`SSL_CERT_FILE` and `SSL_CERT_DIR` stand in the system store's place, as OpenSSL reads them; the other two add to it). A named file that cannot be read or holds no certificate is said, and a certificate signed by an authority that is not trusted is refused with the variable to set. Nothing turns certificate checking off.
- The guide has a page for networks with a proxy, a company's certificate authority, a mirror of the Hub, or no way out: the variables and their order, how to move a downloaded model to a computer with no network, and how to install there from a folder of the release's files.
- `glyd doctor` says how the network is reached: the proxy in effect and the variable that names it (without its user and password), where the certificate authorities come from and how many each source gave, the Hub's address (`HF_ENDPOINT`'s for a mirror), and what switched the network off. A proxy variable that holds no proxy's address and a certificate file that cannot be read are failures with their fix; the support bundle lists the proxy and certificate variables, credentials removed.
- `install.sh` and `install.ps1` say in their headers what they read behind a proxy (`HTTPS_PROXY`, `NO_PROXY`, `CURL_CA_BUNDLE`; cosign's `SSL_CERT_FILE`) and how they install with no network (`GLYD_RELEASE_URL`, a folder of the release's files). The scripts themselves needed no change.
- `--offline` on any command, `GLYD_OFFLINE=1` (and `offline = true` in the config file), or the Hub's `HF_HUB_OFFLINE=1`: nothing is asked of the network. A model that is on the computer runs; one that is not is refused with what to copy where: `glyd pull` it on a computer with a connection, then copy its folder `models--ORG--NAME` into the Hub's cache here.
- `HF_ENDPOINT` (a mirror of the Hub) is read in one place for every command, `glyd login` included.
- Every request goes through the proxy the environment names: `HTTPS_PROXY` for an https address, `HTTP_PROXY` for an http one, then `ALL_PROXY` (capitals, then small letters; `http://`, `https://` and SOCKS proxies), with the user and password of its address where it asks for them, which no message, `glyd doctor` line or support bundle shows. `NO_PROXY` takes hosts and every name under them, addresses, blocks of addresses (`10.0.0.0/8`), a port, and `*`; this computer itself is never asked through a proxy, so `glyd run` reaches its own server with a proxy set. Before, a proxy variable was read the same for every address and `NO_PROXY=example.com` did not cover `hub.example.com`.
- The Hugging Face token is sent to the Hub's own address alone (its scheme, host and port), and never in plain http through a proxy: with an `http://` mirror asked through one, the token is held back and that is said.
- An image a chat request names by URL is fetched through the proxy too, from a host the server looked up and found public; behind a proxy a host the server cannot look up is refused unless `--allowed-media-domains` names it.
- The families whose releases stack a layer's experts in one tensor a matrix run at penguin and at the lossy levels (kestrel, linnet, wren):
  Granite Swash with experts (its stacks as stored), Ergo (each expert's matrix stored turned), Inkling (its gate and up rows interleaved, beside
  the experts every token takes) and Intern-S2 (its banks of experts several layers read). At penguin `glyd run`, `serve` and `prepare` read such
  a release's own files as stored, each matrix packed as it loads, and write nothing to the cache (Intern-S2's penguin is the dynamic route's). At
  the lossy levels `glyd-engine pack` saves each expert's rows cut from its stack as a pack of its own, as it saves the experts of a release that
  stores a tensor an expert, and the loaders read those saves by where each expert's rows are in the stack; `glyd fit` plans these levels where
  they fit (Intern-S2-Mobius at wren on a 24 GB card, granite-swash-3b-a600m at every level on every preset GPU). Ergo's experts, each normed by
  its own weight, keep their second matrices in the block layout at these levels. The saves of the families that already saved are the same files
  as before.
  Checked on a small random model of each layout: the GPU job's `levelcheck` holds kestrel, linnet and wren to the same model at penguin, and on
  an RTX 4080 SUPER `prepare`, `serve` with one completion of 8 tokens, and `fit` ran at penguin, kestrel and wren. No GPU has loaded a release of
  these families.
- The repository's checks and generators that CI runs are Rust, not Python: `cargo xtask gate-docs`, `gen-models` and `gen-reference`
  build and check the guide's pages (scripts/check_tree.sh and scripts/build_site.sh run them; a contributor needs cargo and mdBook, not python3).
- The route tables' tool is `cargo xtask route-tables` (tools/autotune/tables.py before), and its checks are xtask's tests: CI's Versions agree job
  no longer runs Python.
- The kernels job's register check is `cargo xtask kernel-regs`, and the fuzz seeds are `cargo xtask fuzz-seed` (fuzz/seed.py before; OSS-Fuzz's
  build.sh runs it too).
- The `gpu` job's server checks are the engine's own development commands: `glyd-engine concurrentcheck URL` (several users at once against a served
  model), `glyd-engine opscheck MODEL` (health, readiness, metrics, traces and a graceful drain of a `serve` it starts) and `glyd-engine listeners PID`
  (the TCP listeners a process holds, on loopback or not); they were scripts/ci_concurrent_check.py, tests/ops_check.py and scripts/listener_scan.py.
- Starlings' native candidate is checked by `cargo xtask starlings-candidate DIR` (the same refusal codes as scripts/verify-candidate.py), and the
  beta installer's test is a Rust test of starlings-cli (`cargo test -p starlings-cli --test packaging`). The GPU bench and the Homebrew check read
  their JSON with jq, and the release's engine build no longer installs Python.
- scripts/verify_roundtrip.sh corrupts its compressed files with `cargo xtask corrupt IN OUT SEED` (the same mutations for the same seeds as
  the Python it held), so CI's round trip of the CLI needs no Python.
- `scripts/aws_workbench.sh` reads a machine of your own from `GLYD_WORKBENCH_HOST`, where it read `GLYD_HOST`: since the config file's rule gave every option its variable, `GLYD_HOST` is `glyd serve`'s `--host`, and one name meant both.
- `glyd-engine pack` makes its lossless saves in the tiered (`mma`, glyd-v4), 12-bit (`mma12`, glyd-v3) and compact (`a`, glyd-v6) layouts from
  the model's description, as it makes a level's, not from a table of architectures: every family of the described layers (Granite's wrappers,
  LFM, Muse Glimmer and the others whose tensors are bf16) is packed in them with no line of its own in the packer, and each such save of a dense
  model loads as its source. Of a release with routed experts the packer makes these saves too, and the row's loader does not read them: `glyd run`
  at penguin reads such a release's own files (the entry on penguin of releases whose experts are a tensor each). A save of the plain dense kind
  and of Granite is the same files as before. A family whose row of the support table does not make these saves (the Qwen3.5 and Nemotron-H
  layouts, Gemma 4, GLM-5.3-Flash, the dynamic route's families) is refused in the row's words, a release with a tensor that is not bf16 in Glyd's
  words for it. `glyd-gpu pack` without `--plan` keeps the saves the Python package of the releases before v0.36.0 made, byte for byte, for the
  architectures it lists, which are frozen.
- `glyd preflight --costs`, `glyd-engine costs` and the `costs` field of `/v1/glyd/info` describe every model the one-GPU route loads (Gemma 4, the
  plain dense kind and the described families, besides the Qwen3.5 and Nemotron-H layouts, which had a profile alone): the profile is read from the
  model's description and its row of the support table, as the planner reads it, not from a list of two families. The Qwen3.5 and Nemotron-H
  layouts' figures are the same as before. A layer of attention over a window is `sliding_attention` (its ring of the window a sequence's state), a
  layer of a gated short convolution `short_conv`; the experts of a layer whose feed-forward is a block of experts are counted as experts whatever
  its mixer is (the Qwen3.5 layout with experts). `glyd-engine costs --load` loads each of them by its one-GPU loader.
- The GLM layout's lowering (the latent attention on plain residuals, with its indexer and experts) runs a looped span of its layers: each later
  pass runs the span's layers again over the same weights, held once. Each pass keeps its own keys and values (the latents and the indexer's keys),
  a shared indexer takes the picks of its own pass, and the same experts are chosen again by each pass. Between passes: nothing, the final norm, or
  the final norm of the residual plus that of the span's entry. The CPU reference runs the same, and the planner counts the weights once and the
  keys and values a pass. Such a model runs whole on one GPU with every expert there: its layers cut over GPUs, its experts in the expert cache and
  a draft head are refused by name. It runs on operations the engine already had (no kernel changed); a small made-up model of the layout with a
  looped span is a case of the logits checks, recorded on the CPU reference, and of `kindcheck` (`glm-looped`). On a GPU it passes both (CI's GPU job); no
  release has a looped span of this layout.
- The lossy levels on one GPU load a model by the loader of its description's layer kinds, from a table beside the one that chooses the loader of a
  model cut over several GPUs, not by a check of its family in the command line. Nothing a user sees changes: `glyd run` and `glyd serve` load Gemma 4,
  the plain dense kind and the described families, the Nemotron-H layout and the Qwen3.5 layout at their lossy levels with the same plan, the same
  loader and the same tokens as before.
- `glyd-engine intake` says what `glyd fit` and `glyd run` say of a release, level by level: at each level `fit` tries, the release runs (where a
  machine holds it: how much memory, and on which machine, `glyd fit NAME --machine M` says) or is refused in `fit`'s own words, by the functions
  `fit` uses (the dynamic route's lowering, a lossy level's description and what the packer saves). It read the support row's levels before. A test
  holds intake's levels to `fit`'s for every recorded release.
- The Responses API keeps its finished responses (OpenAI's `store`, true where a request does not say): `previous_response_id` goes on from one (its
  turns, then the new input, as one chat request: the KV prefix cache finds the earlier turns' blocks), and `GET /v1/responses/{id}`,
  `GET /v1/responses/{id}/input_items` and `DELETE /v1/responses/{id}` answer in OpenAI's shapes (`POST /v1/responses/{id}/cancel` says a response that
  was not run in the background cannot be cancelled, as vLLM does). `store: false` keeps nothing. In memory only, and bounded where vLLM's store is not:
  `--responses-store N` responses (1,024; 0 keeps none), `--responses-store-bytes N` of their text (256 MiB) and `--responses-store-ttl TIME` since one
  was last used (30m), the one used longest ago going first; each has its `GLYD_` variable and config key, and `glyd service` passes them to each model.
  A response is found only with the bearer key that made it, and its id is 128 random bits. `conversation`, `background` and `item_reference` are still
  refused. `/v1/glyd/info` (`info_version` 12) says the bounds in `limits`.
- `--scheduling-policy fcfs|priority` (vLLM's flag; its `GLYD_` variable and config key, and `glyd service` passes it to each model). `priority` serves
  the waiting requests by each one's `priority` (vLLM's field, read on `/v1/chat/completions`, `/v1/completions` and `/v1/responses`: an int32, the lower
  first, 0 where it is not set), then as they came; where the cache runs out the least preferred running request gives its room back (the newest among
  equals), not the newest; and with `--max-queued-requests` a request that finds the queue full takes the least preferred waiting one's place where it
  is strictly more preferred (that one ends 503 `The request is aborted by a higher priority request.`, SGLang's words). `fcfs`, the default, is the order
  of before, and a `priority` other than 0 is refused 400 in words, as vLLM documents. `/v1/glyd/info` (`info_version` 11) says the policy as
  `limits.scheduling_policy`.
- Adding a model family is a routine of a few commands (the guide's page "Adding a model family", brought up to date): `glyd-engine intake ORG/NAME`
  now says how many of a release's tensors its description reads, the parts it leaves by name with their counts, and whether a row of the support
  table runs it and at which levels (or the refusal `glyd run` would give); with `--record` it says the next step.
- `glyd-engine addfamily [ORG/NAME ...]` does the mechanical parts in order: each release's header recorded where the tests read it, every fixture
  config's missing description recorded, every case's missing reference fixture recorded from the CPU reference on the case's seed, then the lists a
  case's name goes in and everything that is half added, each in a sentence that names the file and what to do (status 3 where anything is).
- A test, `no_family_is_half_added`, fails in those sentences where a family is half added: a case with no reference fixture or a fixture with no case,
  a fixture config with no recorded description or a record with no config, a case kindcheck does not run, a case whose small model holds tensors its
  description does not read, a family README.md lists that no support row runs.
- A new random case needs no line in the logits checks' model maker or the executor's loader: each finds it by the case table, and a family of
  described layers is loaded by the dense loader.
- Granite Vision's text model runs (`granite4_vision`: granite-vision-5.0-4b): it is the dense Granite layout under the release's names, so `glyd fit`, `run`
  and `serve` take it at penguin, kestrel, linnet and wren on one GPU, loaded by the dense loader, its logits divided by its `logits_scaling` as the
  release's own code divides them. What runs is the text model alone: the SigLIP vision tower, the image-newline vector and the window Q-Former
  projectors of the deepstack and spatial features are left by name, so it reads no images.
- `glyd fit` sizes it as its text model: 6.8 GB of its 8.0 GB of files, at penguin on every preset GPU (over 17,321 tokens on a laptop's RTX 4060).
- A small random model of it is a case of the logits checks (recorded on the CPU reference) and of `kindcheck` (`granite-vision`). On a GPU its small model passes the logits check and `kindcheck` (CI's GPU job); no release of it has been loaded on a GPU.
- Ergo (`ergo`, ErgoForCausalLM) is a family of the described layers: `glyd fit`, `run` and `serve` take it at penguin, kestrel, linnet and wren, on
  one GPU. Each layer is an attention, then a feed-forward, each between two norms and added by a gate a channel: the residual times
  sqrt(1 - b^2) plus the normed output times b, b the sigmoid of the block's own parameter. Its attention takes q, k and v as rows of one stored
  matrix; three layers in four see a window of 512 positions with the rotary in interleaved pairs, the fourth the whole context with no positions.
  Its first layer's MLP is dense (relu(x)^2, no gate); the others hold 256 experts of that MLP, 8 a token by sigmoid scores and a choice bias,
  times 2 sqrt(2), each expert's output normed by its own weight before it is weighed, beside a shared expert normed so.
- A description can name a matrix, or a stack of experts' matrices, stored transposed (Ergo's router, shared expert and experts are stored
  [in, out]): the CPU reference and the loader turn each as they read it. An fp32 matrix (Ergo's embedding) and fp32 norm weights are held as bf16.
- Ergo's router is computed as the model's own code and the engines that serve it compute it: its matrix, stored in fp32, is rounded to bf16 before
  the product (accumulated in fp32), and each chosen expert's weight is rounded to bf16 after the scale, in the CPU reference and on the GPU alike
  (the selection kernel's new `MOE_WBF16` flag).
- On the GPU, each pair's row of the experts' second product is normed by its expert's own weight, weighed and summed in fp32 by one new kernel
  (`moe_out_norm_sum`, rows up to 8,192 wide); the shared expert is the lowering's own products and norm, added to the sum.
- Its three releases are read, each at the row's levels. Ergo-bf16 is read as stored. The MXFP8 release (Amazon-FMR/Ergo-mxfp8) holds its routed
  experts in FP8 (E4M3) stacked a layer [experts, out, in] with a byte's power-of-two scale a run of 32 values of a row; the MXFP4 release
  (Amazon-FMR/Ergo) holds them as FP4 (E2M1) codes two a byte ([experts, out, in / 2], a row's even column in its byte's low four bits) with the same
  scales. Both are decoded to bf16 an expert at a time as the loader and the packer read them, each weight the release's own value (the code's
  value times 2^(scale - 127), exact in bf16), then held as the bf16 release's experts are; their lossy saves read each expert's codes by their
  scales. The lossy levels are saves of the experts a pack an expert (the entry on stacked experts).
- Ergo's DSpark draft model (Amazon-FMR/Ergo-dspark, `DSparkDraftModel`) is refused by name, as a drafter released apart from the model it drafts
  for, which holds no embedding and no head of its own.
- `glyd fit` sizes Ergo-bf16 from its files' headers, 2,211.4 GB of bf16: penguin needs about 1,393.1 GiB of GPU memory, and `fit` plans it on no
  preset machine at any level (the row runs on one GPU). The MXFP8 and MXFP4 releases are sized as the bf16 they decode to.
- A small random model of the layout is a case of the logits checks (recorded on the CPU reference), of `levelcheck` at kestrel, linnet and wren
  and of `kindcheck`; on a GPU it passes them (CI's GPU job). The stored forms were checked on the same small model written again with its experts
  stored that way: MXFP8 on the host only, against the bf16 form; MXFP4 on the host (every expert's weights, packs and lossy saves the bf16 form's
  to the byte) and on an RTX 4080 SUPER, where `glyd serve` of both forms at penguin, kestrel, linnet and wren gave the same 16 tokens and top-5
  log-probabilities. The MXFP4 release's tensor names, types and shapes are those its header gave. No release of Ergo has been loaded on a GPU, and
  the CPU reference does not read stacks of codes.
- `glyd fit` refuses what `glyd run` refuses, in the same words: a model of the dynamic route whose description its loaders do not lower (a shape the
  kernels do not take, a part no loader runs) is refused by the plan with the lowering's words, where `fit` sized it before by its config's estimate
  and `run` then refused it at its load. The same holds with no headers to be had (offline, or a directory of its config alone), and for
  `glyd preflight` before anything is asked of the Hub.
- A 16-bit GGUF file (BF16, or F16 and F32 where every value is a bf16 value) of more families now runs: Qwen (Qwen3 and the Qwen3.5 layout,
  dense and with experts), Llama and Mistral's dense decoders, Gemma 4, Granite's layouts with a window (a file whose architecture is
  `granite_swa`), Domyn Edge, Mellum, Nanbeige, Ricursive, Beam, Flint, Kolibri and LFM. These are held on files built in the tests from each
  family's small model; the one released GGUF tried, Granite 4.2's own 16-bit file, says its architecture is `granite` and is refused by name
  ("no family the engine runs has this GGUF form"), so no released GGUF file of these families has been loaded yet. `glyd run`, `serve`, `fit` and the other commands that take a model take the file, a directory of GGUF files or a Hub repo of them, as before
  for Qwen3. The file's metadata becomes the config.json of the family's release and its tensors the release's tensors, what llama.cpp's converter
  changed undone (query and key rows turned for its rotary, norms stored as 1 + w, value heads reordered, products merged, experts stacked), so the
  engine describes and loads the file as it does the release. A decay the converter stores as -exp(A_log) (the Qwen3.5 layout's) is read back
  within an ulp of the release's, and the run says so. The file's tokenizer is read as before (byte-level BPE with a pre-tokenizer the engine
  knows, or SentencePiece): a GGUF whose tokenizer is of another kind, Gemma 4's own among them, is still refused, naming it.
- A GGUF of a family whose file cannot be turned back into the release is refused with the reason: Kimi (the attention residuals' norm and
  projection stored as their product), DeepSeek (FP8 matrices stored as Q8_0, the engram's weights stored as their product), Muse Spark (residual
  gates stored as clamped sigmoids), Mistral Large (Mistral's own layout, the rotary's alpha stored as exp(-alpha)). The other families the engine
  runs whose GGUF form is not read yet are refused by name.
- A GGUF's YaRN or linear rope scaling is read; another kind of rope scaling is refused by name. A quantized GGUF is still refused, naming its types.
- Granite's dense layout runs: Granite 4.2 (`granite`, GraniteForCausalLM) is a family of the described layers, so `glyd fit`, `run` and `serve` take
  it at penguin, kestrel, linnet and wren on one GPU, loaded by the dense loader. Its layers are Llama's with Granite's four multipliers: the embedding's,
  each part's output's before it is added, the scores' in the place of 1 / sqrt(head width), and a divisor of the logits.
- The text models of Granite Speech (`granite_speech`: granite-speech-5.0-2b) and Granite Docling (`granite_docling`: granite-docling-v2) are that
  layout under their releases' names and run the same way. What runs is the text model alone: the speech encoder and its projector, the encoder's
  projection onto the vocabulary in Granite Speech's second file, Granite Docling's vision encoder, its connectors and router, and its three draft
  layers are left by name, so neither reads audio or images. Granite Speech's logits are divided by its text model's `logits_scaling`, as its text
  model's own class and vLLM divide them.
- `glyd fit` sizes each as its text model: Granite 4.2 3B at penguin on every preset GPU; 8B at penguin on a 16 GB card or larger (over 14,065 tokens on
  an RTX 4080 SUPER) and at wren on a laptop's RTX 4060; 30B at penguin on an H100, linnet on an RTX 4090 and wren on an L4. Granite Speech 5.0 2B (3.7
  GB of its 5.0 GB of files) and Granite Docling v2 500M and 2B (0.8 and 3.5 GB of 1.2 and 5.4 GB) at penguin on every preset GPU.
- Granite 4.2's FP8, MXFP4 and NVFP4 releases are refused by their `quantization_config`: the dense loader does not read those formats of this layout.
- Small random models of the three are cases of the logits checks (recorded on the CPU reference) and of `kindcheck` (`granite`, `granite-speech`,
  `granite-docling`). On a GPU their small models pass the logits check and `kindcheck` (CI's GPU job); no release of them has been loaded on a GPU.
- `load_on_startup = true` in a model's section of the config file (llama.cpp's preset key): `glyd service` loads that model when it starts, before a
  request names it; with `pin = true` it stays.
- `glyd service --max-queue N` (Ollama's `OLLAMA_MAX_QUEUE`): the most requests that wait for their model, to be loaded or for room; the next is answered
  503 at once in Ollama's words. `--busy-timeout SECS` (LocalAI's watchdog): a model whose oldest request has run that long is ended and loaded again by
  the next request. Neither is set by default. Each has its `GLYD_` variable and config key.
- llama.cpp's router options on `glyd service`: `--no-models-autoload` (a request for a model that is not loaded is refused 400 `model is not loaded`
  unless its `?autoload=true` says to load it), `--models-memory-margin N` (the MiB a load leaves free beside its model: 768 unless set, as before) and
  `--stop-timeout SECS` (an unloaded model's program is asked to end and killed only past it: 0 unless set, killed at once as before). Each has its
  `GLYD_` variable and config key.
- `--reasoning-budget-message TEXT` (llama.cpp's flag): where a budget ends a reply's thinking, TEXT's tokens are put in before the closing mark and the
  model goes on from them. None unless set; it has its `GLYD_` variable and config key, and `glyd service` passes it to each model.
- The scheduler's settings as options, each off unless set: vLLM's `--max-num-active-seqs N` (fewer sequences run at once than `--users`),
  `--long-prefill-token-threshold N` (a prompt's tokens in a step where another sequence is there), `--prefill-schedule-interval N` (prompts run in one
  round of every N while a sequence decodes), and TensorRT-LLM's `--batch-wait-timeout-ms N` (new requests start together once as many wait as there are
  places, or after N ms). Each has its `GLYD_` variable and config key, and `glyd service` passes them to each model.
- vLLM's streaming flags: `--stream-interval N` (a streamed delta every N tokens where a request names no `stream_interval`, every API's streams),
  `--enable-force-include-usage` (every stream has the usage, at its end and in each chunk) and `--sse-keep-alive-interval SECS` (the seconds of a chat or
  completions stream's silence before a `: waiting` comment: 1 where not set, as before; 0 for none). And `--fingerprint-mode full | hash | custom | none`
  with `--fingerprint-value TEXT`: what a reply's `system_fingerprint` is (`full` where not set, as before; `none` writes null). Each has its `GLYD_`
  variable and config key, and `glyd service` passes them to each model.
- `--max-body-bytes N` (TGI's `--payload-limit` is the same flag) sets the most bytes a request's body may be, as it comes and once inflated: 16 MiB
  where it is not set, as before; past it 413. `/v1/glyd/info`'s `limits.max_body_bytes` says it, and `glyd service` passes it to each model.
- The operator bounds a model's requests: `--max-in-flight N` (the 8,192 requests in flight, now an option), TGI's `--max-concurrent-requests N` (429
  `Model is overloaded` at once), SGLang's `--max-queued-requests N` and vLLM's `--max-queued-tokens N` (`--max-num-queued-tokens`) (503 in their words),
  and SGLang's waiting and running bounds as `--waiting-timeout SECS` and `--running-timeout SECS` (a sequence past one is ended, 503 in SGLang's words).
  None is set by default but the requests in flight. A refusal carries `Retry-After: 1`, is in the shape of its API, and is counted in
  `glyd_requests_refused_total` by its own reason (`concurrency`, `queue_full`, `queued_tokens`, `waiting_timeout`, `running_timeout`). Each has its
  `GLYD_` variable and config key, `glyd service` passes them to each model, and `/v1/glyd/info` (`info_version` 10) says them in `limits`.
- Alpamayo 2's text model runs: NVIDIA's driving policies Alpamayo 2 Edge and Super (`alpamayo2_edge`, `alpamayo2_super`) are a family of the
  described layers, so `glyd fit`, `run` and `serve` take them at penguin, kestrel, linnet and wren on one GPU, loaded by the dense loader. What runs
  is the text model of the policy's vision-language model: Edge's is Cosmos3-Edge's (an MLP of relu(x)^2 with no gate), Super's Qwen3-VL's (Qwen3's
  layers with their q and k norms); each M-RoPE runs as the plain rotary, which it is at a text token's one position. The vision tower and the action
  expert are not read: the model reads no images and writes its trajectory only as tokens. A config's text model may sit in a policy's `vlm_config`.
- `glyd fit` sizes Alpamayo 2 as that text model: Edge's 3.9 GB of bf16 (of 5.3 GB of files) at 2.65 GB at penguin, 1.60 at kestrel, 1.36 at linnet
  and 1.11 at wren, penguin over 32,768 tokens on a GPU of 16 GB or more; Super's 65.6 GB (of 71.6 GB) at penguin on an H100 and at wren on an RTX
  4090 or an L4.
- Small random models of both are cases of the logits checks (recorded on the CPU reference) and of `kindcheck` (`alpamayo-edge`, `alpamayo-super`). On a
  GPU both pass the logits check and `kindcheck` (CI's GPU job); no release of them has been loaded on a GPU.
- Alpamayo 2 Super's repository holds Qwen3-VL's tokenizer, and the model's own tokens are added in code by its readers. Glyd adds them the same
  way as it loads the tokenizer: the 4,000 trajectory tokens `<i0>` to `<i3999>` (ids 151,669 on) and the 29 special tokens after them
  (`<|traj_history_start|>`, `<|cot_start|>`, `<|question_start|>` ...), and holds the ids to the config's `traj_ids` (a tokenizer on which they
  differ is refused). Its trajectory tokens are a prompt's alone: their logits are masked, as vLLM's reader masks them, so a reply never samples
  one (`Head::masked`). A config whose trajectory range leaves the vocabulary is refused. Alpamayo 2 Edge's tokens are not added: no reader of it
  is published to take their names from.
- MiniCPM-V's text model runs: MiniCPM-V 4.6 and 4.7 and MiniCPM-OCR (`minicpmv4_6`, `minicpmv4_7`, `minicpm_ocr`) are in the Qwen3.5 layout's
  row by their wrapper's model type, dense or with experts, so `glyd fit`, `run` and `serve` take them as they take that layout. Their vision tower and
  the merger into the text model's width are not read: the model reads no images.
- `glyd fit` sizes MiniCPM-V 4.7 as the text model it runs: the 1B's 2.0 GB of bf16 (of 3.1 GB of files) at penguin on one GPU over 32,768 tokens,
  from a laptop's RTX 4060 to an H100; the 35B-A3B's 69.3 GB (of 70.4 GB) at penguin on one H100 or A100 of 80 GB, and on an RTX 4080 SUPER with its
  experts in the computer's memory.
- A small random model of the layout under MiniCPM-OCR's wrapper is a case of the logits checks (recorded on the CPU reference) and of `kindcheck`
  (`minicpm`). On a GPU its small model passes the logits check and `kindcheck` (CI's GPU job); no release of it has been loaded on a GPU.
- The operator controls what an image in a request may fetch: `--allowed-media-domains` (vLLM's: only these hosts, each redirect's too),
  `--media-allow-private-urls` (llama.cpp's: hosts on this computer or its network, never fetched otherwise), `--image-fetch-timeout` and
  `--max-image-fetch-size` (30 s and 64 MiB unless set), and `--limit-mm-per-prompt '{"image": N}'` (vLLM's; 16 a prompt unless set, refused past it in
  vLLM's words). Each has its `GLYD_` variable and config key, and `glyd service` passes them to each model.
- `/v1/glyd/info`'s `limits.max_connections` says the front end's cap, 50,000 open connections, where it said null; the code's notes no longer say there
  is no cap.
- A request's W3C `traceparent` header is now its spans' parent: with traces on, its sequences' `glyd.request` spans are in the caller's trace, under the
  caller's span (a header that is not well formed is not taken).
- Every answer says its request's id in `X-Request-Id`: the client's own where it is 1 to 128 plain characters (letters, digits, `-_.:`), else the server's
  number for the request, which a reply's id carries.
- `glyd serve --access-log` (`GLYD_ACCESS_LOG=1`, `access_log` in the config file) writes a line on the standard error for each request answered: the address,
  the method and path (no query, header or body: no prompt, no key), the status, the time and the id.
- A request body may come compressed (`Content-Encoding: gzip` or `deflate`, or SGLang's `x-body-compressed`): it is read as the body it inflates to, and
  refused (413) where it would inflate past 16 MiB; another coding is 415.
- A JSON request that gives a Content-Type other than JSON's is refused in vLLM's words; one that gives none, or the form type `curl -d` sends by default, is read as before. Ollama's API takes any.
- A request names at most 64 stop strings and 128 stop tokens, and a request for a prompt's tokens or their text takes at most twice the context (at least
  131,072 tokens): past them it is refused in words.
- `/metrics` has what a router compares engines by: `glyd_queue_prompt_tokens` (prompt tokens still to run before their first tokens),
  `glyd_queue_prefill_seconds` (an estimate of their time at the rate prompts have run at) and `glyd_batch_tokens` (the tokens running sequences hold), and
  `glyd_sequences_preempted_total` and `glyd_sequences_swapped_total` (in `/stats` before, not in `/metrics`).
- `glyd_requests_refused_total` has a `reason` label beside `code`: `key`, `origin`, `secret`, `host`, `timeout`, `body_size`, `header_size`, `malformed`, and
  a 503's limit (`draining`, `in_flight`, `connections`, `bodies`, `threads`). A query that sums by `code` reads as before.
- Anthropic (`/v1/messages`), Responses and Ollama requests are found and cancelled by id at `/v1/glyd/requests/ID`, as completions are: the message's
  `msg_...` id, the response's `resp_...` id, and `ollama-` with an Ollama request's `request_id`. A cancel of an Ollama reply that was shifted past the context
  now stops the sequence it runs on. SGLang's `/abort_request` ends them too, by id and with no `rid` (an Ollama request by its own `request_id`).
- `POST /v1/glyd/requests/cancel` cancels every request that runs and answers the status of each; it is held as `/abort_request` with no `rid` is (this
  computer's own address and the account's secret in `X-Glyd-Auth`).
- vLLM's grammar options are read from a request's `structured_outputs`, where they were passed over before: `disable_any_whitespace` holds JSON to no white
  space between its tokens, `disable_additional_properties` closes object schemas that say nothing of other properties, and `enable_in_reasoning` holds the
  reply to its grammar from its first token, the thinking's too. A value that is not true or false is refused in words.
- A reply shifted past the context's end through Ollama's API (`"shift": true`) keeps and drops what the request says, as llama.cpp's does: `options.num_keep`
  (or llama.cpp's `n_keep`) keeps the prompt's first N tokens, the BOS token beside them, -1 the whole prompt; `n_discard` drops N tokens a shift in place of
  half. A request that names neither keeps its system prompt and drops half the rest.
- Every streamed reply's head (chat and completions, Messages, Responses, Ollama's lines) says `X-Accel-Buffering: no`, so nginx and proxies like it pass
  each event on as it comes, and carries `X-Prompt-Tokens` and `X-Validation-Time` (milliseconds to make the prompt), TGI's names.
- `glyd service`'s `/v1/models` says each model's `status`: `loaded`, `loading` or `unloaded` (mistral.rs's field), a variant's by the server it runs on.
- Inkling 2 (`inkling2`: Inkling-2-Small) is described from its config and its recorded header, every tensor read at its shape but the vision
  tower and the draft layers, left by name. Its layers are Inkling's (relative-position logits, a log-scaled temperature on the full layers, short
  convolutions with their residual), with parts of their own, each a new option of a layer kind and computed by the CPU reference:
  - queries, keys and relative states clipped to an L2 length after a learned scale (`Attn::clip`); the values normed with no weight;
  - the convolutions' sums divided by sqrt(taps + 1) (`ConvRes::scaled`), and on the full layers the keys' and values' convolutions dynamic: each
    token's own taps, a product of its input, beside the static ones, divided by sqrt(2 taps + 1) (`Attn::kv_dyn`);
  - an attention sink of each token's own product (`Attn::token_sinks`) and an output gate, the sigmoid of a product of the input;
  - on the full layers, the queries', keys' and values' inputs three mixes of the residual, each normed by its own weight (`Attn::kv_in`);
  - residuals mixed by attention over groups of six layers (`DepthMixP::normed`, the block attention residuals): every block reads the normed sources'
    mix by a learned query of its own, and the final norm the mix by the model's (`Collapse::NormedMix`);
  - experts of the soft-capped SwiGLU (the situ activation), chosen by sigmoid scores and a choice bias; the logits capped at 30.
- On the executor, Inkling 2 is a lowering of its own (`dynamic::inkling2`, in the Ling row: penguin on the dynamic route):
  the depth mix kernel takes the normed form (`depth_mix`'s `normed`), the short convolution kernel a divisor (`sc_res`), new kernels run the dynamic
  convolutions (`sc_dyn`, `sc_dyn_rows`) and the L2 clips (`head_clip`), the attention's warp and parts kernels read a sink a row (`AttnArgs::sink_rs`),
  and a full layer's three products are laid out in the projection's rows by copies (`Op::Cols`).
- Inkling 2's release (Inkling-2-Small-MXFP8) loads at penguin: its routed experts, FP8 (E4M3) in stacks whose gate and up rows are interleaved,
  with a byte's power-of-two scale a run of 32 values of a row, are decoded to bf16 an expert at a time as they are read (each weight the release's
  own value), their halves put back, then held as bf16 experts are. `glyd fit` sizes such stacks as the bf16 they decode to, their scales on no
  GPU: on a machine of H100s it plans the release over seven of them with 214 places of its 384 experts a layer. Checked on the host only, against
  the bf16 form of the same small model: no GPU has loaded this release.
- Inkling 2 Mini (`inkling2_loop`) runs its looped layers. Its middle layers run three times: each later pass starts again from the residual and
  the groups of layers the run was entered with, and every query, key, value and feed-forward input of its layers takes a message from the pass
  before (a mix, by a learned query, of the groups that pass closed and the residual it left) through a gate. The description, the CPU reference
  and the executor run it at penguin, one GPU, every expert on it; a looped model cut over GPUs or with its experts in the expert cache is refused
  in words. The release itself is refused, by its stored form: its experts are stored by modelopt (NVFP4 on twenty layers, with an fp32 factor an
  expert that no operation of the experts applies yet, and MXFP8 on four), which no loader reads; a bf16 copy of it runs.
- Small random models of both layouts are cases of the logits checks (recorded on the CPU reference) and of `kindcheck` (`inkling2`,
  `inkling2-mini`). On a GPU both pass them (CI's GPU job), and an RTX 4080 SUPER ran Mini's small model with four users at once and a conversation
  kept and gone on with. No release of either has been loaded on a GPU.
- `/v1/glyd/info` has `instance_id`, a random UUID made once a process: a client or a router that sees another knows the server started again, not that it
  reconnected.
- `logprob_token_ids` (vLLM's field), refused before, is read with `logprobs` on the chat and completions endpoints: each place's log-probabilities list the
  chosen token's, then the ids asked for, in place of the likeliest. vLLM's checks hold, in its words (at most 256 ids, each in the vocabulary).
- `return_token_ids` (vLLM's field), refused before, is read on the chat and completions endpoints: the reply carries its tokens' ids (`token_ids`, the end
  token that ended it last, as many as `completion_tokens`) and its prompt's (`prompt_token_ids`), whole and streamed, where vLLM places them.
- A route another server has and Glyd will not (embeddings, rerank, score, audio, images, LoRA and weight updates, sleep, cache resets, sessions, render,
  native generate, Vertex, Cohere, batches, KServe's tensor routes, and others' operator routes) is answered 501 with one sentence of why and what to use
  instead, not 404, by `glyd serve` and by `glyd service` (which loads no model for it).
- SGLang's `POST /parse_function_call` and `POST /separate_reasoning` run the served model's own readers on a text a client gives: the tool calls (each
  call's `tool_index`, `name` and `parameters`, and the `normal_text` they leave) and the thinking split from the answer (`reasoning_text`, `text`, and the
  blocks with `return_blocks`), read as the server reads the model's replies. Behind the key; through `glyd service` the body names its `model`.
- KServe's v2 health and metadata: `GET /v2/health/live`, `GET /v2/health/ready` (400 while the model loads or the server drains, as the protocol has a false)
  and `GET /v2` (`{"name": "glyd", "version", "extensions": []}`), open as `/health` is, on `glyd serve` and `glyd service`.
- A 501 answer's status line says `Not Implemented` (it said `Internal Server Error`).
- `bad_words` (vLLM's field), refused before, is read on the chat and completions endpoints: each word is made tokens as vLLM makes them, and its last
  token is taken out of a step's row where the reply so far ends with the rest of it. vLLM's bounds hold, in its words (128 words, 1,024 tokens).
- `glyd serve` answers routes other servers' clients call, in their shapes and behind the key: SageMaker's `POST /invocations` (a body with `messages` is a chat,
  one with `prompt` a completion; an embedding's `input` is 501) and `/ping` (open, as `/health`), vLLM's `GET /load` (`{"server_load": N}`, the requests in
  flight) and `GET /tokenizer_info` (the special tokens, the context, the added tokens and the chat template), SGLang's `GET /health_generate` (one token run
  through the engine: 200, or 503 when it does not come in 20 s), TGI's `POST /chat_tokenize` (the templated chat and each token's text and byte range), and
  SGLang's `POST /abort_request`.
- `POST /abort_request` with a `rid` cancels that request as `/v1/glyd/requests/ID/cancel` does; with no `rid`, or `abort_all: true`, it ends every running
  request, and is then held as `glyd stop` is: from this computer's own address, carrying the account's secret in `X-Glyd-Auth` (403 otherwise).
- `glyd service` answers `/ping` and `/load` itself, passes `/invocations` and `/chat_tokenize` to the model the body names, and passes an abort to every loaded
  model (an abort of all carries the account's secret, and the service signs it for each model's port).
- `continue_final_message` (vLLM's chat field), refused before, is read: the conversation's last message is left open and the reply goes on with it, a prefill
  of the answer, rendered as transformers renders it (the end of the turn cut where the message's text ends, no generation prompt). With
  `add_generation_prompt: true`, a call `tool_choice` requires, or a grammar for the reply, it is refused in words.
- `stream_options.continuous_usage_stats` (vLLM's field), refused before, is read with `include_usage`: every chunk of a streamed chat or completion carries
  the usage so far (the prompt's tokens and the choice's tokens up to that chunk) in place of `"usage": null`. Without `include_usage` it does nothing, as in vLLM.
- `stream_interval` (vLLM's request field), refused before, is read on the chat and completions endpoints: a streamed reply sends a delta every N tokens, the
  first token's at once and the rest with the last chunk, the same text as before. Below 1 is refused in vLLM's words.
- `GET /info`, `/model_info`, `/get_model_info`, `/server_info`, `/get_server_info` and `/memory_status` answer what `/v1/glyd/info` answers, behind the
  same key, for the clients of TGI, SGLang and TensorRT-LLM that ask by those names; `glyd service` passes them to a model as it does `/v1/glyd/info`.
- `--max-logprobs N` (vLLM's flag; `max_logprobs` in the config file, `GLYD_MAX_LOGPROBS`) sets how many likeliest tokens a request's `top_logprobs`,
  `logprobs` or `prompt_logprobs` may ask for at a place: 20 by default, as before. Past 64 a step of such a request reads the model's whole row. `-1` (the
  whole vocabulary) is refused at the start with why. `/v1/glyd/info` says the cap in `defaults.max_logprobs`.
- Ollama's `num_ctx` is read per request: at most the server's context, the request is held to it (a chat too long for it loses its oldest turns, or is
  refused with `truncate: false`; the reply ends where that context does, or goes on with `shift`). The model is not loaded again: a `num_ctx` past the
  server's context has the server's, and the reply's last line says so in `num_ctx` (`asked`, `used`). Before, `num_ctx` was ignored.
- Dynamic temperature (`dynatemp_range`, `dynatemp_exponent`) and adaptive-p (`adaptive_target`, `adaptive_decay`, the sampler `adaptive_p`), by llama.cpp's
  fields, in a request and in Ollama's `options`: the temperature follows the list's entropy within the range, and adaptive-p draws tokens whose probabilities
  average its target. Both are off unless set, and adaptive-p runs only where `samplers` names it.
- `samplers` (and `--samplers`) take a preset: `llama.cpp` is llama.cpp's default order (`edskypmxt`, the temperature last), `glyd` Glyd's default, which is
  unchanged. llama.cpp's letter `a` names adaptive-p, and `--sampling-seq` and `--sampler-seq` are taken as `--samplers`.
- A tool call or a thinking whose marks are special tokens of the model's tokenizer is read by the marks' ids, as vLLM's token-id terminals are: such a call is
  held by its grammar (the grammar writes the mark as its token, and the calls' grammar starts at the opening mark's token), where before it went without one.
  The same characters written as text are no mark (a reply that writes `<tool_call>` in its answer is that answer, not a call), and a thinking whose closing
  mark is a special token is split from the answer with `skip_special_tokens` on. `/v1/glyd/info` lists the marks found by their ids in `tool_calls.by_id`
  (`info_version` 8). The families whose marks are text are read as before.
- `--tool-strict function` (vLLM's level of the same name) holds every call the model makes to its envelope: the family's markup and a function of the request,
  its arguments free (a tool that says `"strict": true` has its arguments held to its schema), and a forced call as `forced` does. `docs/serve-api.md` says how
  Glyd's levels map to vLLM's `auto`, `function` and `parameter`; `--tool-strict auto` and `--tool-strict parameter` are refused at the start with why and the
  nearest level, since they would hold some calls otherwise than vLLM does.
- dots3.note (`dots3_note`: dots3-note-prev) is in the GLM-5.3 row by its text model: `glyd fit` and `run` take it at penguin on the dynamic
  route. Its layers are the latent attention of two sorts: over the whole context through GLM-5's indexer, or sliding over a window of 513 with
  latents of 1,024, each sort with its own rotary base; both latents are scaled after their norms, the shared key part is RMS-normed before its
  rotary, and each head's output is gated by a value of its own. The first layer's feed-forward is a dense MLP, the others 256 sigmoid-routed experts
  beside a shared one. Its vision and audio encoders and its draft layer are left by name.
- The latent attention's kernel attends over latents of up to 1,024 (512 before), and a model's latent attentions may each turn by a rotary table of
  their own.
- A small random model of the layout is a case of the logits checks (recorded on the CPU reference) and of `kindcheck`. On a GPU its small model passes the logits check and `kindcheck` (CI's GPU job); no release of it has been loaded on a GPU.
- Granite Switch (`granite_switch`) is refused by name: its control-token LoRA switch (activated-LoRA adapters chosen a token by its latest control
  token) has no layer kind yet.
- Granite Swash with experts (`granitemoe_swa`: granite-swash-3b-a600m) is a family of the described layers: `glyd fit`, `run` and `serve` take it at
  penguin, kestrel, linnet and wren on one GPU. Its layers are the dense Granite Swash's (the embedding, each block's output and the logits scaled, a sink a head, a window of
  128 on the sliding layers), and each feed-forward is a mixture of experts: the router's best 4 of 48 weighed by the softmax over those alone, the
  experts stacked a layer as released, beside a shared MLP added in full.
- A description can name a role as a range of a tensor's rows: the shared MLP's gate and up are the two halves of one stored matrix
  (`shared_mlp.input_linear`), read whole as the shared expert's first product. A description's check holds every tensor so cut to its rows: no row
  read twice, none left out.
- `glyd fit` sizes granite-swash-3b-a600m from its header: penguin 4.1 GB, planned lossless on every preset GPU, and every lossy level
  there too (the entry on stacked experts).
- A small random model of the layout is a case of the logits checks (recorded on the CPU reference), of `levelcheck` and of `kindcheck`. On a GPU its small model passes them (CI's GPU job); no release of it has been loaded on a GPU.
- The host tier of KV pages (#569): the KV blocks of a finished conversation that leave the GPU for another request are kept in the computer's
  memory by their names, in the form the GPU held them (bf16 pages as their bytes, lossless 12-bit pages with their escape chunks and raw slabs, a
  recurrent model's states where the block ends a boundary whose states are kept), and copied back bit for bit when the conversation comes back,
  where the copy costs less than running its tokens again. `--kv-host-memory GIB` (`GLYD_KV_HOST_MEMORY`, `kv_host_memory` in the config file)
  bounds it: 8 GiB by default, within what the computer has free after the experts' memory; 0 turns it off. Eviction is by bytes, a chain from
  its end back and the least recently used first, so a system prompt shared by several conversations stays longest; a block is found only in its
  `cache_salt` scope, and its bytes are read whole against the model (layout, lengths, name, the engine's fingerprint) before they are used.
- It is on for the families the description executor serves, and off, with the reason said, for a model in stages over GPUs and for an engine
  that keeps no finished sequence. A block that leaves the GPU for another request's tokens is copied beside the steps the engine runs, before the
  step that writes over it, and the blocks the next prompt would take are copied ahead beside decode steps. A copy back is priced at the bytes it
  moves and the rates this server's own copies have gone at (measured on a block when the tier is turned on, then on every copy), and is taken
  where that is under four fifths of running the tokens again; one that is declined costs nothing. A block copied back is not copied out again
  when it leaves.
- `/stats` says the tier's state (`kv_host`: on with its bytes, blocks, returns and evictions, `declined`, `owed`, `waited` and the rates of the
  copies, `out_bytes_per_s` and `back_bytes_per_s`; or off with why), `/metrics` has `glyd_kv_host_*`, and the cache's events say a block's true
  tier (`medium`: `gpu` or `cpu`). `glyd fit MODEL --kv-host-memory GIB` counts the tier in the computer's memory beside the plan's weights there
  (`fit --json`'s `kv_host`).
- `usage` counts the tokens of blocks copied back from the host as `prompt_tokens_details.cached_tokens` (`cache_read_input_tokens` on the
  Anthropic endpoint), as it counts those found on the GPU, for a request with a `cache_salt` or on a server started with
  `GLYD_ENGINE_CACHED_USAGE=1`; a request with neither is told no count (seen on the GPU below: 976 to 1,008 of a 1,000-token prefix, 3,936 to
  4,016 of a 4,000-token one).
- Checked on a GPU by `glyd-engine keepcheck CASE --kv-host` (random Gemma 4, Qwen3.5-layout, dense and Kimi-K3 models, bf16 and 12-bit pages, on
  24 blocks a group; a step of CI's GPU job): the conversation's blocks go to the host and come back, and its replies are those of a run that never
  lost a block, token for token.
- Measured on an RTX 4080 SUPER with gemma-4-12B at kestrel (`serve --users 2 --ctx 8192 --no-draft --kv-host-memory 8` against `0`, the same
  prompts; benchmarks/gpu/rtx4080s-kv-host-tier-after-fix-2026-12-03). First token of a conversation's second turn after its blocks left the GPU:
  0.146 s at a prefix of about 1,000 tokens (0.123 to 0.220), where running the prefix again takes 0.287 s, and 0.177 s at about 4,000 (0.171 to
  0.263), where running it again takes 1.155 s. First token of a new prompt, tier on against off on the same documents: +0.3 ms at 1,000 tokens
  (-0.8 to +3.0 ms, 20 conversations) and +0.1 ms at 4,000 (-7.4 to +6.2 ms). A turn that goes on from blocks still on the GPU: +0.2 ms and
  +1.1 ms. The tokens after the first: 0.02 to 0.1 ms a token later. A CI job's container ran during 13 of the record's 20 starts; the starts
  that pair the tier on with the tier off ran alone.
- Not measured: other models, levels and cards; 12-bit KV pages, which are copied as they are taken; models with recurrent states on a real
  checkpoint; replies longer than 16 tokens. Not fixed: the first copy back of a server start is slower than the later ones (0.20 s and 0.24 s
  against 0.14 s and 0.18 s), its displaced blocks going to memory the system has not given yet. A first pass that takes blocks whose copy is
  still owed waits for those it writes, a pass's blocks of each layer group at most; none did in the measured run. Preemption by swap using the
  same store is still to come.
- `glyd service` answers Ollama's `POST /api/show` for a model named by `name`, the field Ollama's earlier clients send, as well as by `model`, as
  `glyd serve` does. The answer is the named model's own server's (its capabilities, defaults and template).
- `--load-mode auto|mmap|lock|direct` (`GLYD_LOAD_MODE`, `load_mode` in the config file) on `glyd run`, `serve`, `service` and `fit` says how the weights are
  read and held. `lock` locks in RAM the weights the computer's memory keeps for the host's reads (the tables read by rows, the experts a codes pack leaves
  mapped); the experts and dense layers kept there are pinned, and so locked, in every mode. `direct` reads the weights bound for the GPU past the page cache
  (O_DIRECT on Linux, F_NOCACHE on macOS, FILE_FLAG_NO_BUFFERING on Windows) and drops the model's files' pages after the load on Linux. `auto`, the default,
  reads the GPU's weights past the page cache where the plan keeps weights in the computer's memory, and through it otherwise; it locks nothing.
- A lock reads the system's limit first (RLIMIT_MEMLOCK, macOS's wired limit, Linux's CAP_IPC_LOCK); one the limit does not hold, or that the system refuses,
  is a warning that names the limit and how to raise it, and the weights stay mapped: the load goes on. `glyd doctor` says the limit.
- `glyd fit` says what each mode leaves in the computer's memory (locked, pinned, in the page cache), and `fit --json` has it as `load`.
- `/v1/glyd/info` says how the weights were read and held (`load`: the mode, its choice, the bytes locked and pinned, the limit and the warnings), under
  `info_version` 7.
- Windows reads the experts of the disk tier past the system's cache as Linux and macOS do (FILE_FLAG_NO_BUFFERING).
- Measured on an RTX 4080 SUPER with gemma-4-12B at kestrel, whose plan puts every weight on the GPU (benchmarks/gpu/rtx4080s-load-modes-2026-12-02;
  the median of five loads a mode from a cold page cache and five from a warm one). `direct` leaves none of the weights' 9.05 GiB in the page cache
  and drops what was there; it is ready in 4.52 s from a cold cache where `mmap` takes 4.98 s, and in 4.60 s from a warm one where `mmap` takes
  4.20 s. `auto` chooses what `mmap` does (4.92 s and 4.20 s). `lock` has nothing to lock on this model (0 bytes) and is `mmap` (4.97 s and 4.19 s).
  The time a token is the same in all four, 15.18 ms. What `lock` locks, that it stays under memory pressure, and what a low limit does were seen
  only on a small random model with mapped tables. Not measured: a released model whose plan keeps weights in the computer's memory, other cards,
  Windows and macOS.
- `--load-mode` takes llama.cpp's spellings of the same modes, so its users' configs work: `mlock` and `mmap+mlock` as `lock`, `dio` as `direct`. Its
  `none` (a plain read with no mapping) is refused in words.
- `prompt_logprobs: N` on the completions and chat APIs: the log-probability of each of the prompt's tokens after the first and the N likeliest at its place, in
  vLLM's shape (a plain completion's in each choice, a chat's in the reply, `null` first; each token with its `logprob`, `rank` and `decoded_token`). The
  prompt is read whole, a token a step, since a cached block holds no logits; a streamed request that asks is refused.
- A plain completion's `echo` with `logprobs` no longer answers 400: its log-probabilities list the prompt's tokens first, by the same path.
- `--return-tokens-as-token-ids` (`GLYD_RETURN_TOKENS_AS_TOKEN_IDS`, `return_tokens_as_token_ids` in the config file, a model's section too) names every
  log-probability's token `token_id:N` where a request does not say otherwise; `/v1/glyd/info` says it in `defaults.return_tokens_as_token_ids`
  (`info_version` 6).
- Model variants: a name over a model that carries a system prompt, messages before the conversation, sampling defaults, and a Jinja chat template, a context and
  a number of users for its server, with no weights of its own. `glyd create NAME -f Modelfile` reads Ollama's Modelfile (`FROM`, `PARAMETER`, `SYSTEM`, `MESSAGE`,
  a Jinja `TEMPLATE`, `LICENSE`; a Go template, `ADAPTER` and a parameter Glyd has no field for are refused by name, with the line), `glyd cp` copies one or gives a
  model a second name, `glyd show` prints a variant's Modelfile, `glyd rm` takes one out, and `glyd ls` lists them.
- `glyd serve NAME` of a variant serves its base with its settings, and writes its defaults into each request that does not set them, through the OpenAI,
  Anthropic and Ollama APIs; `/api/show` says its Modelfile, its parameters, its system prompt and its base.
- `glyd service` serves variants over their base: two variants of one base load the base once (one that sets a context, users or a template has a server of its
  own). `/v1/models` and `/api/tags` list each variant, marked, with its base; the service now answers `GET /api/tags` itself. Its `/api/create` and `/api/copy`
  keep a variant over a downloaded model, with the account's secret, and name a field Glyd does not take in the refusal; `/api/delete` takes one out.
- `glyd serve` writes nothing in the model store: its `/api/create` and `/api/copy` answer 501 with where to make a variant, and its `/api/delete` removes nothing.
- `glyd service` manages the models over HTTP: `POST /api/pull` (and `/v1/glyd/pull`) fetches a model from the Hub with its progress as Ollama's clients read
  it (the size and the disk's room said before a byte is fetched, then each file's `completed` of its `total`; a pull that was cut off goes on where it stopped),
  `DELETE /api/delete` (and `/v1/glyd/delete`) takes a model out of the store as `glyd rm` does (a model in use is not removed), and `POST /v1/glyd/load` loads one
  and answers when it is ready.
- `GET /v1/glyd/events` on the service streams every change: a model `loading`, `ready`, `load_failed`, `unloaded` (and why), `evicted`, and a pull's or a
  delete's progress.
- Each of these requests carries the account's secret (`X-Glyd-Auth`, as `glyd stop` sends it) and comes from this computer's own address unless the service is
  started with `--allow-remote-manage`; a pull over HTTP is off unless it is started with `--allow-pull` (`allow_pull = true` in the config file), and the refusal
  says how to turn it on. `glyd stop`'s unload, the pins and the shutdown are now refused from another computer too, unless `--allow-remote-manage` is given.
- Inkling (`inkling_mm_model`: Inkling and Inkling-Small) is a family of the described layers: `glyd fit`, `run` and `serve` take it at penguin, kestrel,
  linnet and wren, on one GPU with every expert on it. Every sixth layer attends over the whole context and the others over a window, with heads of their own; no rotary, but
  relative-position logits (each token's own product mixes a learned bank of biases by distance), queries and keys normed a head, and on the full
  layers a temperature that grows with the log of the position. The keys, the values and the attention's output each pass a short convolution with
  its residual, and so does each feed-forward's output (four states a sequence, a layer). The first layers' MLP is dense times a learned scalar; the
  others are experts chosen by sigmoid scores and a choice bias, beside shared experts the router weighs among them, times a learned scalar. Its gate
  and up are stored with their rows interleaved and put back as they are read. The embedding is normed by its weight, and the head divides the final
  state by the width's multiplier. Its towers and draft layers are not read.
- On the GPU, the relative bias and the temperature are added in the attention's warp kernels (such a layer takes no tensor-core prompt kernel, no
  library decode and no 12-bit pages); the convolutions are kernels of their own (`sc_res`, `sc_res_rows`), each in place over its sequence's
  state; the shared experts follow the routed ones in the experts' stacks, every token choosing them by a choice bias past any score.
- `glyd fit` sizes Inkling-Small from its header: penguin about 335.4 GiB on one GPU, and no preset machine has a GPU that holds it at any level,
  so no plan is made. The expert cache places none of its shared experts, so none of its experts is kept in the computer's memory. Its lossy
  levels are saves of the experts a pack an expert (the entry on stacked experts).
- A small random model of the layout is a case of the logits checks (recorded on the CPU reference), of `levelcheck` and of `kindcheck`. On a GPU its small model passes them (CI's GPU job); no release of it has been loaded on a GPU.
- Tool calls are held to their tools' schemas in every family's markup that has a grammar (the XML of Qwen3.8, GLM-5.3, DeepSeek-V4's DSML, Muse's
  ATEM, Kimi-K3's tags, Gemma 4's own syntax, and rows derived from a template), the calls a model makes of its own accord too: the grammar starts at a call's opening mark
  and lets go at its close, so the reply's free text is not masked, and each of several calls is held anew. Muse's and Kimi-K3's forced calls are held
  now (Kimi-K3's with each call's `index` written as 1). A held call of Kimi-K3's own accord (`tool_choice` auto) is not looked for inside its
  think channel: the tools' mark written there starts no grammar. Gemma 4's calls have an entry of their own.
- `--tool-strict off|forced|all` (`tool_strict` in the config file, `GLYD_TOOL_STRICT`) sets how strictly calls are held: `forced` (the default) holds
  the calls `tool_choice` forces, and others where a tool says `"strict": true`; `all` holds every call, but where every tool says `"strict": false`;
  `off` holds none. `/v1/glyd/info` says the level in `tool_calls.strict`.
- A forced call of GLM-5.3 with a text parameter is held to the end of its value as GLM-5.3 writes it (with no new line after it): before, the grammar
  waited for a new line that never came.
- A model whose chat template writes its tool calls in a markup no row of the table has still gets tool calls: the server renders the template with a
  call and without one and derives the row of its calls and its thinking from the difference. `/v1/glyd/info` says whose row reads the calls in
  `tool_calls.row` (`written` or `derived`, `info_version` 5).
- A template that takes tools but writes no call the server can read is refused with a sentence that says so, which `/v1/glyd/info` gives in
  `tool_calls.refused`; its `capabilities` (and `/api/show`'s) no longer list `tools`.
- One parser reads every family's tool calls and thinking: a family's markup is a row of a table (its calls' shape and marks, how a value is typed, the
  marks of its thinking), and the opening of a forced call and its grammar come from the same row. A family whose calls are a block in its text is added
  as a row, with no code ([docs/tool-call-rows.md](docs/tool-call-rows.md)). What every family's replies stream is unchanged, byte for byte.
- A streamed request with `"return_progress": true` (llama.cpp's field) is told how far its prompt has been read: after each chunk of a long prompt, a chunk of no
  choices with `prompt_progress` (`total`, `cache`, `processed`, `time_ms`), rising to the prompt's length before the first words; tokens found in the cache count
  as done at once. The Anthropic stream says it as a `prompt_progress` event, Ollama's as a line with no words. A request that does not ask gets the same bytes as
  before, and the `: waiting` comment stays.
- The chat page shows how much of a long prompt has been read while it waits for the answer.
- A reply can be held to a grammar in GBNF, llama.cpp's form: the `grammar` field on the chat and completions endpoints. The server reads it into the grammar
  engine it has (llguidance) a character at a time, as llama.cpp reads it; a GBNF text that does not read is refused, 400, with its line, and token references
  (`<...>`) are refused by name, and so is a grammar whose groups are nested more than 64 deep. vLLM's `guided_grammar` and `structured_outputs.grammar` written in GBNF (`root ::= ...`) are read as GBNF too.
- `/v1/glyd/info` lists `gbnf` among `reply_forms`.
- The samplers llama.cpp's clients ask for, by llama.cpp's request fields: DRY (`dry_multiplier`, `dry_base`, `dry_allowed_length`, `dry_penalty_last_n`,
  `dry_sequence_breakers`), XTC (`xtc_probability`, `xtc_threshold`), locally typical (`typical_p`), top-n-sigma (`top_n_sigma`), Mirostat 1 and 2 (`mirostat`,
  `mirostat_tau`, `mirostat_eta`) and `repeat_last_n` for the penalties. Ollama's `options` of the same names reach them.
- A request's `samplers` sets the order the samplers run in (names, or llama.cpp's letters); `--samplers LIST` (`samplers` in the config file, `GLYD_SAMPLERS`)
  sets the server's. The default is today's order, so a request that names none of the new fields draws the same tokens as before, seed for seed, and greedy
  decoding is unchanged. `/v1/glyd/info` says the order in `defaults.samplers` (`info_version` 4), `/props` in `params.samplers`.
- A draw with one of the new samplers, or another order, is made on the host from the row of logits; the others are drawn on the GPU as before.
- `glyd fit` refuses a config.json whose width or head count no model has, by name, where a hidden size of 1e19 was a crash in the planner's page sizes (found by the config fuzzer).
- A LongCat-Flash release (`LongcatFlashForCausalLM`, whose config names no model type) is a family of its own: `glyd fit` and `run` take it at
  penguin on the dynamic route, on one GPU or with its layers cut over several, every expert of a stage on its GPU. Each of its layers is two latent
  attentions and two MLPs, then the shortcut-connected experts, which read the normed input of the layer's first MLP and add their output after its
  second. Its experts include ones that are the identity (a chosen one adds its weight times the input), chosen with the routed ones by one softmax
  of the router's fp32 logits plus a choice bias, unnormalized, times 6; its latent attentions scale their normed latents. Its norms are the release's
  (the normed value rounded to bf16, then times the weight) and its logits bf16. Its draft layer is not read.
- On the GPU, the identity experts are routed nowhere by the experts' products and their weights times the input join the routed experts' sum, one
  rounding in all (one kernel takes two more arguments, `moe_sum_host`). The shortcut's input is a slot of its own, which the first MLP's norm writes
  and the experts read. The latents' scales multiply their norms' weights at load: exact for the release's query latent's factor of 2, one more
  rounding of each weight for its key-value latent's factor of sqrt(12).
- `glyd fit` sizes LongCat-Flash-Chat from its files' headers, 1,121.3 GB of bf16 (560.7B parameters, 32.2B a token): penguin needs about 752.7 GiB of
  GPU memory, which no machine of the presets has, and the expert cache does not hold identity experts yet, so no expert is kept in the computer's
  memory and no plan is made.
- A small random model of the layout is a case of the logits checks and of `kindcheck`. On a GPU its small model passes the logits check and `kindcheck` (CI's GPU job); no release of it has been loaded on a GPU.
- A Nemotron-Labs Dory release is a family of the described layers: `glyd fit`, `run` and `serve` take it at penguin, kestrel, linnet and wren on one
  GPU, loaded by the dense loader. Its layers are the normalized GPT's: every norm is a weightless L2 norm, and each attention's or MLP's output moves
  the residual toward it at a learned rate a channel. Its queries, its attention's gate and its MLP's gate and up are scaled a channel, and its logits
  a vocabulary entry. Its middle 20 layers run twice, each pass starting from the norm of the residual plus that of the residual the loop began with,
  with keys and values for each pass. It runs on operations the engine already had (no kernel changed).
- `glyd fit` sizes NVIDIA-Nemotron-Labs-Dory1.0-4B from its description, 7.95 GB of bf16 as released: 5.4 GB at penguin, 3.2 GB at kestrel, 2.8 GB at
  linnet and 2.3 GB at wren. A token's keys and values are 57,344 bytes over the 14 layers that attend to the whole context (its windowed layers hold
  1,024 positions each). It plans penguin over 32,768 tokens on a GPU of 16 GB or more, and kestrel over as many on a laptop's RTX 4060.
- Looped depth whose passes each start again from the loop's entry runs, in the CPU reference and on the GPU in a model of these layers. Refused by
  name: Dory's `recurrent_kv_cache_mode` "last_loop" (the earlier passes reading the last pass's keys and values) and a config whose keys its two
  readers default differently, left unsaid.
- A small random model of the layout is a case of the logits checks and of `kindcheck`. On a GPU its small model passes the logits check and `kindcheck` (CI's GPU job); no release of it has been loaded on a GPU.
- A reply held to a grammar (`response_format`, `structured_outputs`, `guided_*`, `grammar`) on a model that thinks first now thinks before its answer: no
  mask while it thinks, and the grammar holds from the token after the closing mark (`</think>`), so the reply has `reasoning_content` and an answer valid
  against the schema; a thinking budget bounds the wait. Before, the thinking was closed in the prompt. Kimi-K3 thinks by its template's default: after
  `<|close|>think<|sep|>` the server writes `<|open|>response<|sep|>` and the grammar holds from there. Muse thinks unless told not to: the prompt opens
  its message to itself, and after `<|eom|>` the server writes `<|start|>assistant to=user<|message|>`. Gemma 4 thinks where the request turns thinking
  on: the prompt opens its thought channel, as its own template does after a tool's answer. Not so: thinking turned off (`enable_thinking: false`,
  `--no-think`), a forced tool call, a prompt that does not open the thinking, `structured_outputs.enable_in_reasoning`, and Inkling, whose held reply
  begins in a text block the prompt opens.
- Fix: a Muse reply held to a grammar from its first token had no text (the answer followed no message head). The prompt now begins the message to the user.
- A schema or grammar that fails to compile is kept in the grammar cache with its reason: the same one asked for again is refused without a compile.
  `/metrics` counts the compiles (`glyd_grammar_compiles_total{outcome}`) and the grammars found in the cache (`glyd_grammar_cache_hits_total`).
- Kimi-K3's, Gemma 4's and Muse's were checked on the test engine with each family's own chat template and a test tokenizer that has the family's marks as
  tokens of their own. Not run with a loaded model or the families' own tokenizers.
- `glyd service` honours a request's `keep_alive` (Ollama's field: `"10m"`, a number of seconds, 0, or a negative for no end) for the model it names, from that
  request on; a request with none gives the model its own again (its section of the config file, else `--keep-alive`). Two models told different times unload
  at their own times.
- Ollama's `/api` requests now go through `glyd service` to the model they name. A chat with no messages, or a generate with no prompt, loads the model and runs
  nothing; with `keep_alive: 0` it unloads the model and loads nothing. `GET /api/ps` on the service lists each loaded model with its own `expires_at`.
- `glyd service pin MODEL` and `glyd service unpin MODEL` pin a model while the service runs (beside `pin = true` in the config file): a pinned model is never
  unloaded when idle, nor to make room for another, nor by a request's `keep_alive: 0`; `glyd stop` still unloads it.
- `glyd ps` shows `pinned` or `never` where a model does not unload by time, and `/v1/glyd/service` gives each model's `keep_alive_secs`, `expires_at` and
  `pinned`.
- A chat longer than the context is answered through Ollama's API (`/api/chat`, `/api/generate`) with its oldest turns dropped, where before it was refused:
  whole turns, the oldest first, the system prompt and the newest turn always kept, a tool call never parted from its result. `"truncate": false` refuses it as
  before. The last line says what was dropped (`"truncated": {"messages": M, "tokens": N}`), and `prompt_eval_count` counts the prompt as it ran.
- The OpenAI and Anthropic APIs still refuse such a chat unless the request asks: `truncate_prompt_tokens` (vLLM's field: -1 for as much as fits, or a number of
  tokens) and, for a plain prompt, `truncation_side`, which were refused before; the Responses API takes `"truncation": "auto"`. The reply then says what was
  dropped in the same `truncated` field.
- Ollama's `"shift": true` (off unless asked for) lets a reply go on past the context's end: the oldest half of what the model has read after the system prompt
  is dropped and the rest read again. This changes what the model has read; the last line says the tokens dropped (`shifted_tokens`).
- `sha2` moves to 0.11.3: 0.11.2 was withdrawn from crates.io.
- Looped depth runs: a model whose layers run more than once over the same weights, pass after pass. A description says which layers loop, how many
  passes, and what is done to the residual between them. The engine holds the looped weights once, on disk and on the GPU, and keys and values for each
  pass. It is in the CPU reference and on the GPU, where it uses kernels the engine already had (no kernel changed).
- A Nanbeige release is a family of the described layers: `glyd fit`, `run` and `serve` take it at penguin, kestrel, linnet and wren on one GPU, loaded
  by the dense loader. Its Llama layers run `num_loops` times, with the final norm between passes unless `skip_loop_final_norm` is set.
- `glyd fit` sizes Nanbeige4.2-3B from its description, 8.3 GB of bf16 as released: 5.6 GB at penguin, 3.4 GB at kestrel, 2.9 GB at linnet and 2.4 GB
  at wren. A token's keys and values are 180,224 bytes, twice a model of its 22 layers with no loop. It plans penguin over 32,768 tokens on a GPU of
  16 GB or more, and kestrel over 14,477 tokens on a laptop's RTX 4060.
- A description can loop a section of the layers as well as all of them. A loop runs in the layouts whose entries say so (plain pre-norm layers of
  one attention and one MLP, as here; Dory's; the GLM layout's latent attention; Inkling 2 Mini's). Refused by name: a loop in any other layout,
  passes that share the last pass's keys and values, and a loop over layers with a mixer's state.
- A small random model of the layout is a case of the logits checks and of `kindcheck`. On a GPU its small model passes the logits check and `kindcheck` (CI's GPU job); no release of it has been loaded on a GPU.
- `glyd-engine intake` names looped depth as a kind the engine has, and says a release's passes.
- A request can bound its reply's thinking: `thinking_token_budget` (vLLM's field; llama.cpp's `reasoning_budget_tokens` and `thinking_budget_tokens` too), and
  the Anthropic API's `thinking.budget_tokens`. After that many tokens of thinking the server puts the family's closing reasoning mark in the reply and the
  model goes on to its answer. `--reasoning-budget N` (and `reasoning_budget` in the config file, for each model) sets the server's default; 0 is no thinking.
  A model with no reasoning marks takes the field and ignores it; a request with no budget is answered as before.
- The usage of a chat reply says the thinking's share of its tokens (`completion_tokens_details.reasoning_tokens`; `output_tokens_details.reasoning_tokens`
  in the Responses API) on a model whose thinking the server follows.
- `glyd serve` and `glyd service` read one config file (TOML): a `[global]` section and a `[model."NAME"]` section for each model, with the context, the
  users, the level, the keep-alive, `pin`, the chat template's file and defaults, and the sampling defaults. It is `glyd/config.toml` in `$XDG_CONFIG_HOME`,
  else `~/.config` (on Windows `%APPDATA%`), or the file `--config FILE` or `GLYD_CONFIG` names. A key the file does not have stops the start and is named.
- Every flag of `glyd serve` and `glyd service` in the command table has an environment variable by one rule: `GLYD_` and the flag's name in capitals
  (`--keep-alive` is `GLYD_KEEP_ALIVE`). One order holds for every setting: the flag, then the environment, then the file, then the default.
- `glyd config show [serve | service] [MODEL]` prints the merged settings and where each came from (`--json` for a program); `glyd config path`, `glyd config
  schema` and `glyd config page` print the file's place, its JSON schema (`docs/config.schema.json`, marked unstable until 1.0) and its page (`docs/config.md`).
- `glyd completion bash | zsh | fish | powershell` prints a shell's completion script, made from the same table of commands and flags.
- New flags for the sampling a request gets where it names none: `--temperature` (`--temp` as before), `--top-p`, `--top-k`, `--min-p`,
  `--repetition-penalty`, `--presence-penalty`, `--frequency-penalty`.
- In `glyd service`, a model's section gives it a keep-alive of its own and `pin = true` keeps it loaded until `glyd stop` names it.
- `glyd serve` and `glyd service` take the chat template's settings at the start: `--chat-template FILE` serves a Jinja file in place of the model's own
  template, or gives a model that ships none its template (a file that does not parse stops the start with its line named); `--chat-template-kwargs JSON`
  sets default template arguments, which a request's `chat_template_kwargs` override key by key (`--no-think` is the argument `enable_thinking: false`);
  `--reasoning-effort-map JSON` says what the template is given for each `reasoning_effort`, another effort or template arguments.
- `GET /v1/glyd/info` says whether the chat template is the model's, Glyd's or the operator's (`chat_template.source`) and lists the operator's defaults
  (`defaults.chat_template_kwargs`, `defaults.reasoning_effort_map`), from `info_version` 3. The `system_fingerprint` changes when one of these defaults does.
- A Ricursive release (Ripple) is a family of the described layers: `glyd fit`, `run` and `serve` take it at penguin, kestrel, linnet and wren on one
  GPU, loaded by the dense loader: each part between two norms, attention heads of a width of their own with normed queries and keys, windowed layers
  with the rotary and whole-context layers with no positions, an output gate of a value a channel, and a gated MLP whose gate and up are held to a
  limit.
- A value residual runs: each layer's values are a product of the blend of the layer's input and the scaled embedding, by a learned number a layer. It
  is in the CPU reference and on the GPU, where it uses kernels the engine already had (no kernel changed).
- `glyd fit` sizes Ripple-65B-Preview from its description, 129.6 GB of bf16 as released: 87.5 GB at penguin, 52.9 GB at kestrel, 44.8 GB at linnet and
  36.7 GB at wren. It plans kestrel on an A100 of 80 GB and an H100; a GPU of 24 GB or less holds no level of it.
- A small random model of the layout is a case of the logits checks and of `kindcheck`. On a GPU its small model passes the logits check and `kindcheck` (CI's GPU job); no release of it has been loaded on a GPU.
- `glyd-engine intake` names a value residual as a kind the engine has.
- An Intern-S2-Mobius release is described: `glyd-engine intake internlm/Intern-S2-Mobius` reads its config and every tensor of its checkpoint, and
  the CPU reference of the layer kinds computes it. Its layers are the Qwen3.5 layout's, each with its own gated shared expert, and its routers and
  routed experts are four banks of 2,560 beside the layers, each read by every fourth layer and named once in the description. An optional scale a
  channel of each part's output (`layer_scale`, which the release does not have) is described too.
- The executor runs a bank held once: a later layer runs the bank's router and experts on its own normed input and adds its own shared expert, and its
  block holds that shared expert alone. The selection kernel takes up to 2,560 experts (it took 1,024). `glyd fit` counts each bank once and plans the
  release at penguin on one GPU that holds it whole (an H100 or an A100 of 80 GB, a DGX Spark); a bank and the layers that read it are not cut over GPUs
  nor kept in the expert cache, and are refused in those words. At kestrel, linnet and wren a save holds each bank's experts a pack an expert (the entry on
  stacked experts).
- A small random model of the layout is a case of the logits checks, of `levelcheck` and of `kindcheck` (`intern`). On a GPU it passes them (CI's
  GPU job); no release of it has been loaded on a GPU.
- An AliceAI release is a family of the dynamic route: `glyd fit`, `run` and `serve` take it at penguin, on one GPU or its layers cut over several,
  its experts on the GPUs or in the computer's memory as released. Its layers are the Kimi delta attention closed by a gated full attention, every
  feed-forward sigmoid-routed experts beside a gated shared expert, each block's input the depth mix of the groups of layers before it. Its draft
  layer is left by name. On a GPU its small model passes the logits check and `kindcheck` (CI's GPU job); no release of it has been loaded on a GPU.
- The Kimi delta attention's forget gate can have no lower bound (the softplus decay: the delta rule's kernels take a bound of 0 for it), which is how
  AliceAI's runs; and the depth mix's norm can be times one plus its weight, rounded once (the kernel's new `plus1` argument), beside Kimi-K3's.
- `glyd fit` plans an AliceAI release from its header, 162.6 GB of files: on a machine of eight H100s its layers cut over seven GPUs with every expert
  on them; on one GPU of 80 GB with 200 GiB of memory, its experts (103.7 GiB) in the computer's memory with 311 places a layer on the GPU. A card of
  24 GB or less with 56 GiB of memory holds none.
- A small random model of the layout is a case of the logits checks and of `kindcheck`, held to the CPU reference on its routers' choices.
- `GET /v1/glyd/info` says how the model is served: the chat template's text and whether it is the model's own or Glyd's, whether the template takes
  tools, thinking and a system message, the capabilities, the modalities, the default sampling and output limit, the reader of the model's tool calls and
  the forms a reply can be held to. The answer carries an `info_version`, raised each time the answer gains fields (the entries that add them say theirs): 12 in this release;
  `api` stays `glyd-serve/1`.
- `GET /props` answers the same in the shape llama.cpp's clients read (`default_generation_settings`, `chat_template`, `chat_template_caps`,
  `total_slots`), behind the API key.
- `/api/show` has the server's defaults in `parameters` and the chat template's text in `model_info` under `tokenizer.chat_template`; its
  `capabilities` are the list the info gives.
- Through `glyd service`, `GET /v1/glyd/info?model=NAME` and `GET /props?model=NAME` are the named model's.
- Every chat, completion and Responses reply of `glyd serve` has a `system_fingerprint` (`glyd-VERSION-HASH`), in each chunk of a stream too. It is
  the same across restarts with the same build, model, level and settings, and changes when the level, the chat template, the context or a
  sampling default does. `/v1/glyd/info` says it, and `glyd service` passes each model's through.
- `GET /version` answers the build's version with no key, on `glyd serve` and on `glyd service`.
- `glyd serve` returns a prompt's token ids: `POST /v1/glyd/tokenize` with `"return_tokens": true` answers `tokens` (the ids the engine runs for
  the request) beside the count, each token's string with `"return_token_strs": true`, and a chat's rendered prompt in `prompt`. Without it the
  answer is the count alone (`prompt_tokens`, `max_model_len`), as before.
- `POST /v1/glyd/detokenize` turns a list of token ids back into text.
- The same endpoints answer at `/tokenize` (always with the ids), `/detokenize` and `/apply-template` for programs written for vLLM and
  llama.cpp (`content`, `add_special` and `with_pieces` are read). All of them are behind the API key, as `/v1` is.
- A Beam release is a family of the described layers: `glyd fit`, `run` and `serve` take it at penguin, kestrel, linnet and wren on one GPU, its
  experts in the computer's memory where the GPU does not hold them. Sliding layers turn with the rotary and full layers run with no positions, their
  queries scaled by position; the attention's output is gated a channel with a bias a head; each part sits between two norms and is added by a
  residual of two factors of its depth; its experts are chosen inside the best groups, with no shared expert, and its head is soft-capped. Its
  routers, fp32 as released, are held as bf16. On a GPU its small model passes the logits check and `kindcheck` (CI's GPU job); no release of it has been loaded on a GPU.
- A block's residual can keep the residual times one constant and add the block's output times another, each block its own pair (Beam's
  depth-scaled residual), on the GPU by the gated residual's operation.
- An attention's queries can be scaled by their position, (1 + (position + 1) / base)^power, and its output gate can add a bias a head (two new
  arguments of the attention's preparation kernel and one of its gate).
- `glyd fit` sizes a Beam release from its description, 1,002.5 GB of bf16: 677.8 GB at penguin, 411.2 GB at kestrel, 348.7 GB at linnet and 286.3 GB
  at wren. It plans kestrel on a machine of H100s with 1,800 GiB of memory, its experts in the computer's memory.
- A small random model of the layout is a case of the logits checks and of `kindcheck`, held to the CPU reference on its routers' choices.
- An A.X-K2 release is a family of the latent attention on plain residuals: `glyd fit`, `run` and `serve` take it at penguin on the dynamic route, on
  one GPU or its layers cut over several, its experts on the GPUs or in the computer's memory as released. Its products are FP8 with a scale a block
  of 128 as released, held as they are.
- A block's norm can be a gated RMS norm on the GPU (the RMS norm, then times the sigmoid of a low-rank product pair of its value), where it ran in the
  CPU reference alone.
- A latent attention's queries and its output gate can be one product of the normed and the raw query latent, a head's query values then its gate
  values, which is how A.X-K2 makes them; and its indexer's rotary can turn its channels in halves beside an attention that turns interleaved pairs.
- A router can leave the experts of the groups it does not keep at a rank of 0 instead of out of the choice (the experts' selection kernel's new
  `MOE_GZERO` flag), as A.X-K2's does.
- `glyd fit` plans an A.X-K2 release from its header, 694.4 GB of files: on a machine of eight H100s with 1,800 GiB of memory, its layers cut over the
  eight GPUs and its experts (630.2 GiB) in the computer's memory. One GPU of 80 GB or less with 200 GiB of memory holds none.
- A small random model of the layout is a case of the logits checks and of `kindcheck`, held to the CPU reference on its routers' choices and its
  indexers' picks. On a GPU its small model passes the logits check and `kindcheck` (CI's GPU job); no release of it has been loaded on a GPU.
- Apertus 1.5's text model is a family of the described layers: `glyd fit`, `run` and `serve` take its layout at penguin, kestrel, linnet and wren on
  one GPU, loaded by the dense loader: attention with its queries and keys normed and the llama3 rotary, and an MLP of no gate whose activation is the
  xIELU, its four numbers each layer's own. Its head holds the text's rows alone, so a prompt of image or audio codes is refused; its image and audio
  tokenizers are not read.
- The xIELU activation runs on the GPU (the experts' kernels' new `moe_xielu`, its numbers read from the model's tensors) and in the CPU reference.
- `glyd fit` sizes Apertus 1.5's 8B layout from its published config, 17.2 GB of bf16: 11.6 GB at penguin, 7.0 GB at kestrel, 6.0 GB at linnet
  and 4.9 GB at wren; penguin on an RTX 4090, an RTX 4080 SUPER, an L4 and an H100. The release's weights are gated on the Hub, so its file
  headers have not been read.
- A small random model of the layout is a case of the logits checks and of `kindcheck`. On a GPU its small model passes the logits check and `kindcheck` (CI's GPU job); no release of it has been loaded on a GPU.
- A Kolibri-1 release runs: `glyd fit`, `run` and `serve` take it at penguin, kestrel, linnet and wren, on one GPU, its experts in the computer's
  memory where the GPU does not hold them, as a family of the described layers: attention with its queries and keys normed, windowed layers with the
  rotary and whole-context layers without, each part between two norms, and experts chosen by their router's logits plus a choice bias and weighed by
  their sigmoid scores, beside a shared expert added in full. Its products and experts are FP8 with a scale a block of 128 as released, read as bf16.
- A router's choice bias can be added to its logits instead of its scores (the experts' selection kernel's new `MOE_LBIAS` flag), which is how
  Kolibri-1 chooses its experts.
- `glyd fit` sizes a Kolibri-1 release from its description, 156.2 GB of bf16: 105.5 GB at penguin, 63.8 GB at kestrel, 54.1 GB at linnet and 44.3 GB
  at wren. It plans kestrel on an A100 of 80 GB and an H100, and linnet on an RTX 4090 and an RTX 4080 SUPER with its experts in the computer's memory.
- A small random model of the layout is a case of the logits checks and of `kindcheck`, held to the CPU reference on its routers' choices. On a GPU its small model passes the logits check and `kindcheck` (CI's GPU job); no release of it has been loaded on a GPU.
- North's text model runs: `glyd fit`, `run` and `serve` take it at penguin, kestrel, linnet and wren on one GPU, as a family of the described layers
  loaded by the dense loader. Its layers are Cohere's parallel blocks on LayerNorms with no bias, which the executor now norms with a LayerNorm of its own
  operation; its windowed layers turn by M-RoPE, the plain rotary at a text token's one position, and its full layers have no positions. It reads no
  images: its vision tower and the features it adds to the text's layers are not read, and a prompt with an image is refused by name. Its pooling setting,
  for embeddings, is not read.
- `glyd fit` sizes North-Micro-Vision-Instruct as the text model it runs, 3.89 GB of bf16 of the 4.97 GB its file holds: 2.63 GB at penguin, 1.59 GB at
  kestrel, 1.35 GB at linnet and 1.10 GB at wren. It plans penguin over 32,768 tokens on a laptop's RTX 4060, an RTX 4080 SUPER, an RTX 4090, an L4 and an
  H100.
- A small random model of the family is a case of the logits checks and of `kindcheck` (`north`), its fixture the CPU reference's. On a GPU its small model passes the logits check and `kindcheck` (CI's GPU job); no release of it has been loaded on a GPU.
- Command A+ (Cohere2 MoE) runs: `glyd fit`, `run` and `serve` take it at penguin, kestrel, linnet and wren on one GPU, as a family of the described
  layers, its experts in the computer's memory where the GPU does not hold them. Each layer is a parallel block, one norm then the attention and the
  feed-forward from it; the attention's rotary turns interleaved pairs, on the windowed layers and the dense first ones, and the other full layers have
  no positions; the experts are weighed by the softmax of the chosen logits alone or by their sigmoids, beside a shared expert averaged with them or
  added. A config the family's readers read two ways is refused by name.
- `glyd fit` sizes North-Mini-Code-1.0 from its description, 61.0 GB of bf16: 41.2 GB at penguin, 24.9 GB at kestrel, 21.1 GB at linnet and 17.3 GB at
  wren. It plans penguin on an A100 of 80 GB and an H100, linnet on an RTX 4090 and wren on an L4 with every expert on the GPU, and kestrel on an RTX
  4080 SUPER with its experts in the computer's memory.
- A small random model of the family is a case of the logits checks and of `kindcheck`, with the softmax of the chosen logits and an averaged shared
  expert, held to the CPU reference on its routers' choices. On a GPU its small model passes the logits check and `kindcheck` (CI's GPU job); no release of it has been loaded on a GPU.
- A layer may be a parallel block, as Cohere's are: attention and the feed-forward both read one normed input, and both outputs are added to the residual
  in one step. The CPU reference computes it, and the executor runs it in the families whose description is the whole of them: one norm a layer, the
  attention and the feed-forward from it, then the residual plus the attention's output plus the feed-forward's, summed in that order as the release's
  readers sum them, on the operations the engine had. Another route's model with such a block is refused by name.
- Homebrew 6 loads a formula from a third-party tap only once it is trusted: the install lines say `brew trust --formula surya-koritala/glyd/glyd`
  before `brew install surya-koritala/glyd/glyd`, and the release's install check trusts it as a user does. Without it, Homebrew 6 refuses the formula
  ("Refusing to load formula surya-koritala/glyd/glyd from untrusted tap").
- An LFM model saved by `glyd-engine pack` at kestrel, linnet or wren now loads: its attention layers' gate matrix, which the save keeps in bf16 beside
  the packed q, k and v, is packed at load and joined to them, as the engine stacks the four. Before, loading such a save failed (q's pack read as the
  attention's whole product). Models run from the Hub were not affected. Every family on the dense engine is now checked to load from its save as from
  its source, matrix for matrix.
- Cosmos3-Edge's text model runs: `glyd fit`, `run` and `serve` take `nvidia/Cosmos3-Edge` at penguin, kestrel, linnet and wren on one GPU, as a
  family of described layers loaded by the dense loader. Its MLP of two products and no gate, relu(x)^2 between them, runs on the experts' activation
  kernel's relu-squared mode, and its M-RoPE (base 1e8, sections 24, 20 and 20) runs as the plain rotary over the head, which is what it is at a text
  token's one position. It reads no images: its SigLIP-2 vision encoder is not read, and a prompt with an image is refused by name. Its diffusion
  generator, whose tensors its text model's shards hold beside it, is not read either.
- A checkpoint whose root index names shards in folders of the repo (Cosmos3-Edge's `transformer/` and `vision_encoder/`) is read by that index: the
  reader opens each shard in a folder inside the model's directory (a path with `..`, a root or a drive is refused, and so is a folder linked out of the
  directory); `glyd-engine intake`, `fit` and the other header readers follow the index into its folders by ranges; and a download takes only the
  shards that hold a tensor the model's description reads. For Cosmos3-Edge that is the two shards of `transformer/` (6.7 GB, the generator's 2.85 GB
  in them, since a shard is fetched whole); the vision encoder's shard (0.98 GB) and the VAE are not downloaded.
- `glyd fit` sizes Cosmos3-Edge as the text model it runs, 3.89 GB in bf16 of the 7.72 GB its index's shards hold: 2.63 GB at penguin, 1.59 GB at
  kestrel, 1.35 GB at linnet and 1.10 GB at wren. It plans penguin over 32,768 tokens on an RTX 4080 SUPER, an RTX 4090, an L4 and an H100.
- A small Cosmos3-Edge model in the release's layout (its shard in a folder, named by the root index) is a case of the logits checks and of
  `kindcheck` (`cosmos`), its fixture the CPU reference's. On a GPU its small model passes the logits check and `kindcheck` (CI's GPU job); no release of it has been loaded on a GPU.
- A Flint release runs: `glyd fit`, `run` and `serve` take it at penguin, kestrel, linnet and wren, on one GPU, its experts in the computer's memory
  where the GPU does not hold them, as a family of the described layers: attention with its queries and keys normed and a learned sink a head, windowed
  layers with the rotary and whole-context layers without, dense first layers, then experts chosen by sigmoid scores with no choice bias beside a
  shared expert added in full. A config that leaves out its lists of layers is refused by name: the family's readers read such a config two ways.
- `glyd fit` sizes a Flint release from its description, 79.6 GB of bf16: 53.7 GB at penguin, 32.5 GB at kestrel, 27.5 GB at linnet and 22.6 GB at
  wren. It plans penguin on an A100 of 80 GB, and kestrel on an RTX 4090 and an RTX 4080 SUPER with its experts in the computer's memory.
- A small random model of the layout is a case of the logits checks and of `kindcheck`, held to the CPU reference on its routers' choices. On a GPU its small model passes the logits check and `kindcheck` (CI's GPU job); no release of it has been loaded on a GPU.
- A Muse Glimmer release runs: `glyd fit`, `run` and `serve` take it at penguin, kestrel, linnet and wren, on one GPU, as a family of the described
  layers. Its text model is read: Gemma's four norms times one plus their weight, those after a part at an epsilon of their own, the embedding normed
  with no weight, the queries and keys normed with no weight and the queries scaled, each channel of the attention's output gated by a product of its
  own, windowed layers with the rotary and whole-context layers without, and the logits scaled, then soft-capped. Its vision tower is left by name.
- `glyd fit` sizes a Muse Glimmer release from its description, 55.7 GB of bf16: 38.5 GB at penguin, 24.4 GB at kestrel, 21.1 GB at linnet and
  17.8 GB at wren. It plans penguin on an A100 of 80 GB and linnet on an RTX 4090; an RTX 4080 SUPER holds no level.
- The engine's dense layer takes these forms as described, on the operations it has: a norm after each block at an epsilon of its own, every block's
  norms times one plus their weight beside a final norm times its weight, an embedding normed with no weight, and an output gate a channel. A small
  random model of the layout is a case of the logits checks and of `kindcheck`, held to the CPU reference. On a GPU its small model passes the logits check and `kindcheck` (CI's GPU job); no release of it has been loaded on a GPU.
- A Hunyuan release (Hy4 Flash) runs: `glyd fit`, `run` and `serve` take it at penguin on the executor, its layers in stages over the machine's GPUs
  where one does not hold it, every expert on the GPUs, the n-gram memory's four tables in the computer's memory (the checkpoint's files mapped, a
  pass's rows read as it asks for them). It is bf16 as released and read as it is stored. Its drafter and its vision tower are left by name.
- `glyd fit` sizes a Hunyuan release from its files' headers: 440.5 GB of files, of which the n-gram tables are 126.7 GB (118.0 GiB, in the computer's
  memory) and 311.2 GB of bf16 the text model's rest; penguin, its only level, holds that on the GPUs in 307.3 GB (286.2 GiB). It plans penguin on a machine of
  eight H100s, its 42 layers in stages over seven of them, and holds no level on one GPU of 16, 24 or 80 GB. `glyd pack` saves no level of it: no save
  holds an n-gram memory yet.
- No GPU has loaded a release yet.
- An ERNIE 5.5 release runs: `glyd fit`, `run` and `serve` take it at penguin on the executor, its layers in stages over the machine's GPUs where one
  does not hold it, every expert on the GPUs. It is bf16 as released and read as it is stored. Its DSpark drafter is described and not loaded: the
  model runs without it, and drafting with it is refused by name (its targets are read after their layers, which the executor does not do yet).
- `glyd fit` sizes an ERNIE 5.5 release from its files' headers: 599.6 GB of files, 559.6 GB of bf16 without the drafter's 40.0 GB, 403.2 GB
  (375.5 GiB) at penguin, its only level. It plans penguin on a machine of eight H100s, its 43 layers in stages over seven of them, and holds no
  level on one GPU of 16, 24 or 80 GB: the expert cache does not hold its experts yet, so none are kept in the computer's memory. `glyd pack` saves
  no level of it.
- No GPU has loaded a release yet.
- A Ling release runs: `glyd fit`, `run` and `serve` take it at penguin, on the engine's executor, its layers cut over a machine's GPUs and its
  experts in the computer's memory where the GPUs do not hold them. Its FP8 matrices with fp32 block scales are held as released: the delta attention's
  and the latent attention's products and the dense MLP's as the library's FP8, each latent attention's kv_b as its codes with their scales, the experts
  and the shared MLP as released, in the expert cache too. It runs without drafting: its draft layer is not read.
- `glyd fit` plans a Ling release from its files' headers: 129.3 GB of files (0.9 GB of them its vision tower and 3.1 GB its draft layer, neither of
  which it reads), 248.8 GB in bf16; the GPUs hold its FP8 matrices in a layout of 9 bits a value, more than the files' bytes (140.9 GB on eight
  H100s, every expert on the GPUs, its layers over seven of them). On one GPU of 80 GB with 200 GB of memory it plans penguin with its experts
  (112.5 GiB) in the computer's memory; a GPU of 16 or 24 GB with 56 GB of memory holds none.
- A small Ling model in the release's stored form is read as released at penguin and to the same bytes as its bf16 twin at the block levels, on the
  host, and is a case of the logits checks and of `kindcheck` (`ling-released`), held to the CPU reference on its routers' choices. No GPU has loaded
  a release yet.
- A Mistral Large release runs: `glyd fit`, `run` and `serve` take it at penguin, on the engine's executor, its layers cut over a machine's GPUs and
  its experts in the computer's memory where the GPUs do not hold them. Its FP8 matrices, whose fp32 block scales are stored under Mistral's own name
  (`X.qscale_weight`), are read by the name its description gives them and held as released: every product as the library's FP8, the indexer's query
  product as its codes with their scales, the experts and the shared MLP as released, in the expert cache too. Its files, a consolidated checkpoint
  (`consolidated.safetensors.index.json` and its `consolidated-*.safetensors` shards), are read by their index as transformers' form is.
- `glyd fit` plans a Mistral Large release from its files' headers: 1,060.5 GB of files (3.4 GB of them its vision encoder and 4.2 GB its draft
  model, neither of which it reads), 2,098.7 GB in bf16. On a machine of eight H100s with 1.8 TB of memory it plans penguin, its layers on two GPUs
  and its experts (958.7 GiB) in the computer's memory; one GPU of 80 GB with 200 GB of memory, or a GPU of 16 or 24 GB, holds none.
- A small Mistral Large model in the release's stored form is read as released at penguin and to the same bytes as its bf16 twin at the block levels,
  on the host, and is a case of the logits checks and of `kindcheck` (`mistral-released`), held to the CPU reference on its routers' choices and its
  indexers' picks. No GPU has loaded a release yet; it runs without drafting.
- `glyd fit` counts a tower's and a drafter's tensors apart from the model's layers where their names hold `layers.` (a vision tower's
  `vit.layers.N`, a drafter's `dfly_layers.N`) and where a tower's names say no `vision` (a patch merger's, Ling's projection of its tower's features).
- A MiniMax M3 release runs: `glyd fit`, `run` and `serve` take it at penguin, kestrel, linnet and wren, on one GPU, its experts in the computer's
  memory where the GPU does not hold them. Its stored forms are read as released by the scales its description names, and each matrix is decoded on
  the host to bf16 as it loads, then held lossless at penguin or packed at the level: its products' FP8 with a byte's power-of-two scale a run of 32,
  its routed experts' NVFP4 (4-bit codes, an FP8 scale a run of 16 and the scales' own fp32 scale), and its fp32 routers, each weight rounded to bf16
  as the release's serving code holds them by default.
- `glyd fit` sizes a MiniMax M3 release as the bf16 model its description makes, 852.4 GB, at each level's bits: 575.5 GB at penguin, 348.2 GB at
  kestrel, 295.0 GB at linnet and 241.7 GB at wren, where the release's files are 250.1 GB. It plans kestrel on a machine of eight H100s with 1.8 TB
  of memory, its experts in the computer's memory (312.6 GiB) with places of them on one GPU, and holds no level on one GPU of 80 GB with 200 GB of
  memory or on a GPU of 16 or 24 GB.
- A small MiniMax model in the release's stored forms loads to the same bytes as its bf16 twin at every level, on the host, and is a case of the logits
  checks and of `kindcheck` (`minimax-released`), held to the CPU reference on its routers' choices and its index heads' picks. No GPU has loaded a
  release yet. Its vision tower and its draft model (a checkpoint of its own beside the release's) are not read; `glyd pack` of the release is refused
  by name (it runs as it is).
- Hunyuan's n-gram memory runs on the engine's executor: its rows read through the compressed vocabulary the checkpoint holds, each row normed, the
  keys' and the value's products with their biases, the value normed with its weight and each stream's scale beside its gate; the pad token adds
  nothing. The small random model of the layout has it on two layers, held to the CPU reference, and an RTX 4080 SUPER holds it there.
- ERNIE 5.5's layout runs on the engine's executor: compressed and latent attention layers on four residual streams whose norm has its epsilon outside
  the root, each attention's heads mixed at a low rank and gated by its query latent, the latent layers' sinks and window beside their indexer's picks,
  two routers whose sigmoid scores add with a learned scale an expert, experts in a latent, the logits corrected in four parts, and the checkpoint's
  transposed matrices and scalars read as stored. A small random model of the layout is a case of the logits checks and of `kindcheck`, held to the CPU
  reference on its routers' and indexer's choices; an RTX 4080 SUPER held every layer of it and its logits to that reference.
- The vLLM path is gone: no Python tool, no vLLM plugin, no `glyd-gpu` package on PyPI, and `GLYD_WITH_VLLM` and `GLYD_ENGINE` are not read.
  `glyd run` and `glyd serve` are Glyd's engine on every machine; a model of a family it does not run yet is refused with exit 3, and
  `glyd supports MODEL` says so before anything is downloaded.
- `pip install glyd` installs the `glyd` program itself, a binary wheel for Linux x86_64 and aarch64 and macOS arm64 with no Python code (the
  Python `glyd` module, its `Store` binding and the `gpu` and `vllm` extras are gone). The engine is not in the wheel: on Linux with an NVIDIA GPU
  `curl -LsSf https://getglyd.com/install.sh | sh` installs it, and the wheel's `glyd run` says so.
- On a computer with an earlier release's Python tool, install.sh says so and leaves it: `uv tool uninstall glyd` removes it (where its link
  holds `~/.local/bin/glyd`, install.sh asks for that before it installs).
- Hunyuan's layout runs on the engine's executor: the latent attention with a sink a head, over the tokens its compressed indexer picks (each closed
  group of tokens one key, the best groups and the query's own) or, on the sliding layers, in a window of the last tokens; four residual streams that
  do not mix, each block's output normed before the streams take it; experts in a latent of their own projections. A small random model of the layout
  is a case of `kindcheck` and of the logits checks, held to the CPU reference.
- MiniMax's layout runs on the engine's executor in bf16: norms times one plus their weight, grouped-query attention sparse by the indexer that keeps
  blocks of positions by their best key (a choice a key head: the query heads of a key head attend to the blocks its index head keeps, the query's own
  block always among them), the SwiGLU whose gate's sigmoid has a gain and whose up is shifted by 1 (in the dense MLPs, the experts and the shared
  expert), and sigmoid-routed experts with a choice bias beside a shared expert, their sum scaled. A small random model of the layout is a case of the
  logits checks and of `kindcheck`, held to the CPU reference on its routers' choices and its index heads' picks.
- A sparse layer of this kind runs on the attention kind's own kernels and keeps its keys and values in bf16 pages; a window or sinks on such a layer are
  refused by name. The same SwiGLU with no gate, or with its limit on the activated gate, is refused by name.

## v0.35.1 — 2026-11-28

- The terminal chat of `glyd run` takes `/exit`, `/quit`, `/?` and a `"""` message that starts and ends on a line with text, says so for a slash word
  that is no command, cleans the model's text of control characters, and says when an answer was cut off or the window is nearly used; the chat
  through the background service has the same commands and shows the thinking.
- The docs' default path names no Python: `GLYD_WITH_VLLM=1` and `pip install "glyd[vllm]"` are in a section of their own for the vLLM path,
  which is frozen (security fixes only).
- Mistral Large's layers are on the engine's executor: the latent attention with its queries as one product scaled by the logarithm of their position,
  a rotary of YaRN's frequencies times the model's learned factors, layers with no positions beside layers with them, layers that attend to an earlier
  layer's latents with their own expansion, and an indexer that reads the layer's input through a LayerNorm and scales its queries by position; beside
  them the dense MLP, softmax-routed experts with a shared MLP, and the head capped at 30 tanh(x / 30). A small random model of the layout is a case of
  `kindcheck` and of the logits checks, held to the CPU reference.
- Mistral Large does not run from its release yet: the family is in no row of what `fit`, `run` and `serve` take. Its release's FP8 matrices keep their
  scales under a name the executor's loaders do not read, its draft model and its vision side are unread, and a layer that attends to another layer's
  latents is refused by name where those are held in 12-bit pages. A model split across GPUs keeps such a layer with the layer it reads.
- The release's own tools are Rust: `cargo xtask bump-version X.Y.Z` (and `--check`) sets the version in every file that carries it and puts
  `changelog.d/`'s entries under the release's heading, and `cargo xtask bump-formula X.Y.Z` points the Homebrew formula at a release. They write the
  same files as `scripts/bump_version.py` and `scripts/bump_formula.py`, which are gone, as are the GPU job's `scripts/ci_*_check.py` and
  `ci_restore_mtimes.py` (`cargo xtask ci-plan-check`, `ci-doctor-check`, `ci-restore-mtimes`); `cargo test -p xtask` holds what the scripts wrote.
- A MiMo release is read by the loader of the engine's executor, and is no longer refused. Its two stored forms are read where the loader reads a
  matrix, by the scales the model's description names: the fused attention matrices' FP8 with block scales that start again at each shard, and the
  experts' packed 4-bit codes. Each such matrix is decoded on the host to the bf16 its codes and scales stand for, and then goes the way a bf16
  matrix does: packed at the plan's level (kestrel, linnet, wren), or held lossless at penguin. The 4-bit experts decode exactly; a fused FP8
  weight is the bf16 nearest its code times its block's fp32 scale. A small model in the release's stored forms loads to the same bytes as its bf16
  twin at every level, on the host. It is a case of the logits checks and of `kindcheck` (`mimo-released`), held to the CPU reference on its
  routers' choices, as the other cases with free routers are: an RTX 4080 SUPER held every layer kind of it and loaded its experts word for word,
  and took one near-tied expert choice the other way from the reference. No GPU had loaded a release when this was written.
- `glyd fit` sizes a MiMo release as the bf16 model its description makes, at each level's bits, not at its files' bytes: the release's files are
  172.9 GB, and the engine holds it in 174.9 GB at wren, 213.5 GB at linnet, 252.1 GB at kestrel and 416.9 GB at penguin. It plans linnet on a GPU
  of 80 GB with 200 GB of memory, its experts in the computer's memory, and holds no level on a GPU of 16 or 24 GB. A release stored quantized is
  not held as released: penguin is not smaller than bf16 would be.
- FP8 with fp32 scales under a release's own name and in blocks of any size (Mistral Large's), FP8 with a byte's scale a run of 32 and NVFP4 experts
  (MiniMax's) are read by the same loader code, and held to their bf16 twins at the loader. Those two families' layouts do not run on the executor
  yet, so their releases do not load.
- Still not done for MiMo: its draft layers are not read, so it runs without drafting; `glyd pack` of a release stored in these forms is refused by
  name (the release runs as it is); its layers are not cut over several GPUs.
- Ling's layers are on the engine's executor: the Kimi delta attention on plain residuals (each sequence's states counted in the plan), the latent
  attention with its queries as one product and its output gated by one value a head, experts chosen inside the best groups, and the SwiGLU limit on
  the activated gate a layer, the shared MLP's another than its experts'. A small random model of the layout is a case of `kindcheck` and of the logits
  checks, held to the CPU reference.
- Ling does not run from its release yet: the family is in no row of what `fit`, `run` and `serve` take. Its draft head is refused by name, and
  neither its FP8 matrices nor its experts in the computer's memory have been loaded on a GPU.
- The engine's reader of stored weights decodes two more forms of FP8 on the CPU reference, by the scales a model's description names rather than by a
  fixed suffix, the block read from the scales' shape and the config's `weight_block_size`: fp32 scales a block under another name (Mistral Large's
  `X.qscale_weight`), and a byte's power-of-two scale a run of 32 columns of a row (MiniMax M3's products: the weight is its E4M3 value times
  2^(scale - 127)). The executor's loaders read `weight_scale_inv` with fp32 scales, as before.
- FP8 block scales that start again at each shard of a fused matrix are read on the CPU reference: MiMo V2's `qkv_proj`, cut for its key heads'
  shards, holds a grid of scales a shard (4 x 27 rows of blocks where one grid over the matrix would be 106), and each shard is decoded with its own.
- MXFP4 experts stored under a release's own names are read on the CPU reference: MiMo V2's `X.weight` (4-bit codes two a byte) with `X.weight_scale`
  (a byte's power-of-two scale a run of 32), the bytes compressed-tensors packs as `X.weight_packed`. With the two forms of FP8 above, a MiMo V2
  release's tensors all decode on the CPU reference; the executor does not load them yet.
- NVFP4 is read on the CPU reference, as compressed-tensors packs it (MiniMax M3's experts): 4-bit E2M1 codes two a byte (`X.weight_packed`), an FP8
  E4M3 scale a run of 16 (`X.weight_scale`) and the scales' own fp32 scale (`X.weight_global_scale`), which divides: a weight is its code's value times
  its run's scale over that number. `X.input_global_scale` is the activations' and is not read.
- MiMo's layout runs on the engine's executor in bf16: attention heads of 192 with values of 128, the values times the family's factor, the three attention
  products as one matrix stored in shards, sliding layers with a sink a head, and experts routed by sigmoid scores with a choice bias. A small random model
  of the layout is a case of the logits checks and of `kindcheck`, held to the CPU reference.
- MiMo's draft layers are not read.
- An attention layer with heads of 192, or with values narrower than its queries and keys, runs on the attention kind's own kernels and keeps its keys and
  values in bf16 pages; narrower values with an output gate are refused by name.
- MiniMax is described: `glyd-engine intake` reads its config and its checkpoint whole but the vision tower and its projectors (layers of a
  grouped-query attention with a sparse indexer, three dense MLPs then sigmoid-routed experts beside a shared expert). Two forms are new to the
  layer kinds and computed by the CPU reference: an indexer on grouped-query attention that keeps blocks of positions by their best key, a choice a
  key head, and the SwiGLU whose gate's sigmoid has a gain and whose up is shifted by 1. Its stored formats are named, FP8 with a scale a run of 32
  and 4-bit experts with FP8 scales a run of 16 under one scale a matrix; no loader reads them yet. It does not run yet: the executor refuses the
  indexer and the activation by name.
- Hunyuan is described: `glyd-engine intake` reads every key of its config (the text model's and the drafter's), holds each to the form the family
  computes, and says its layers (latent attention with a compressed indexer and in a window, a dense feed-forward and experts in a latent, residual
  streams, an n-gram memory); the released checkpoint's text model is read whole. The layer kinds say what its layers add, each with its CPU reference:
  a window on the latent attention that is all a query reads, residual streams that do not mix with each other, an n-gram memory whose compressed
  vocabulary is in the checkpoint and whose rows and value are normed, and an indexer that pools each closed group of tokens into one key and always
  keeps the query's own group. The drafter and the vision tower are parts the description leaves, by name: the text model runs without them, and
  drafting is not described. The family is described, not run: the executor refuses each of these parts by its name.
- LFM runs. `glyd fit`, `run` and `serve` take the family on one GPU at penguin, kestrel, linnet and wren: its short convolution layers and its attention
  gated a head are on the engine's executor, in kernels of their own, and each sequence's convolution state is counted in the plan.
- A layer of the engine's dense kind may now be a gated short convolution in the attention's place; a convolution with biases is refused by name.
- Mistral Large is described: `glyd-engine intake` reads its config and its checkpoint whole (a latent attention with a sparse indexer in every layer,
  a layer in four without positions, layers that attend to an earlier layer's latents, softmax-routed experts with a shared one, a capped head). The
  latent attention gains four forms, each computed by the CPU reference: queries scaled by the logarithm of their position, latents shared across
  layers, learned rotary frequencies, and an indexer that reads the layer's input. It does not run yet: the executor refuses each form by name.
- ERNIE is described: `glyd-engine intake` reads every key of its config, holds each to the form the family computes, and says its layers (compressed
  attention and latent attention, a dense feed-forward and experts in a latent, residual streams, a drafter); the released checkpoint is read whole, its
  drafter too. The layer kinds say what its layers add, each with its CPU reference: an attention's output gate from the query latent, a low-rank mix of
  the heads' outputs, sinks on the latent attention and a window of its last tokens read beside its indexer's picks, an indexer whose rotary pairs its
  channels its own way, routers whose scores add with a learned scale an expert, residual streams whose norm has its epsilon outside the root, a four-part
  correction of the logits, a drafter whose targets are read after their layers, and matrices stored transposed. The family is described, not run: the
  executor refuses each of these parts by its name.
- Mellum runs at penguin where the GPU holds it whole: `glyd fit` and `glyd run MODEL:penguin` plan its experts lossless on the GPU.
- A described family with experts that one GPU does not hold whole at kestrel, linnet or wren now loads as its plan says: its experts in the
  computer's memory with places on the GPU. Before, the plan said so and the loader put every expert on the GPU.
- Ling is described: `glyd-engine intake` reads its config and its checkpoint whole but the vision tower (layers of the Kimi delta attention with a
  latent attention closing each group, grouped sigmoid-routed experts beside a shared MLP, a draft head). Two forms are new to the layer kinds and
  computed by the CPU reference: a latent attention's output gate of one value a head, and a SwiGLU limit held on the activated gate. It does not run
  yet: the executor refuses the layout, the gate and the limit by name.
- LFM is described: `glyd-engine intake` reads its config and its checkpoint whole (layers of three sorts: a gated short convolution, attention over
  the whole context, attention with a window; a norm after each part as well as before it; each attention head's output gated by one value). The gated
  short convolution is a new layer kind, computed by the CPU reference. It does not run yet: the executor refuses the convolution and the gate by name.
- The codes-pack class and its folder are now named **Ibis** (`ibis/`, the guide's Ibis page, `Ibis CI`). Nothing a command line takes changes:
  `qwenserve`, `tools/serve.sh` and the pack format are as they were.
- The five-bit level is now named **linnet** (it was "swift" before v0.35.1). `MODEL:linnet`, `glyd fit`, `glyd models` and the pre-packed
  repos' names (`glyd/NAME-linnet`) use the new name. The earlier name is still read where it is already written: a save's manifest, a
  pre-packed repo's name, and a tag on a command line; nothing writes it.
- MiMo V2 is described: `glyd-engine intake` reads its config and its checkpoint whole (two sorts of attention layer, values narrower than the queries
  and scaled, sinks on the sliding layers, a dense MLP or a mixture of experts a layer, its draft layers as draft heads).
- Four more families run: Domyn Edge, Granite Swash (dense), Mellum 2 and Aion 1.0. `glyd fit`, `run` and `serve` take them on one GPU: Domyn Edge,
  Granite Swash and Aion at penguin, kestrel, linnet and wren; Mellum 2 at kestrel, linnet and wren (its experts are not held lossless on one GPU yet).
- The engine's dense layer takes more of what recent families are built of: a norm after each block as well as before it, queries normed with no weight,
  a learned sink a head in the attention (in the attention kernels), a scaled embedding, residual and logits, a mixture of experts as a layer's
  feed-forward, and a rotary scaled the same at every length (yarn, linear, Llama 3's). A family built of these needs a description and nothing else:
  it is sized from its description and loaded by the dense loader.
- The first consumer benchmark of a release against llama.cpp is in the tree: v0.35.0 on an RTX 4080 SUPER (`benchmarks/consumer/v0.35.0/rtx4080s`),
  every side's command lines and logs beside the page. Decode, one user: Gemma 4 12B 65.6 tokens/s at kestrel against llama.cpp's 61.7 at Q6_K, and
  90.5 at wren against 82.1 at Q4_0 of Google's QAT checkpoint; Nemotron 3.5 Lightning 126.1 at wren against 85.1 at Q4_K_M (a file of 6.18 bits a
  weight against wren's 4.53). llama.cpp answers the first token of a 4K prompt sooner on Gemma at four bits (1.00 s against 1.09) and uses less
  GPU memory on Gemma (9.8 against 11.8 GB at four bits).
- `glyd-engine intake MODEL` (a development build): the first step of adding a model family, or of meeting a new release of one. It reads a Hub
  repository's config and file headers by ranges (no weights), tries to describe the model, and prints in one pass every config key that is not
  understood, every tensor not read or missing, a new family's keys and tensor groups, and signs of the layer kinds it needs; `--record` writes
  the header the family's tests hold. A config with several keys the builder does not know now names all of them, not the first. The guide has a
  page, "Adding a model family".
- The consumer benchmark's llama.cpp side is measured as intended: each of llama.cpp's 4 slots has 8,192 tokens (its context is shared by its
  slots, so `-c 8192 -np 4` refused the 4K prompt), a GGUF that could not be made says why in the row's `.skip`, Gemma 4 converts (the newest
  transformers over the one llama.cpp pins), and `glyd-engine bench --against` no longer marks a result contended for the memory of the server it
  measures. Nemotron 3.5 Lightning is counted at its 32.9 billion parameters.
- The consumer benchmark (`scripts/consumer_bench.sh`) runs its 16 GB rows: Nemotron 3.5 Lightning is measured at wren with its experts in the
  computer's memory (the server takes the steps its plan marks), and Qwen3.8-27B, which fits a 16 GB card at no level, is no longer a 16 GB row.
  A run whose server loaded another level than the row's is set aside and not shown as that row's result.

## v0.35.0 — 2026-11-27

- The `glyd-gpu` wheel no longer holds the engine's program. Since the engine carries the GPU library's kernels as well, a wheel with both the libraries and the engine was 124 MB, and PyPI takes at most 100 MB. The installer (`curl -LsSf https://getglyd.com/install.sh | sh`) puts `glyd-engine` on the PATH, where the Python package's `glyd run` and `glyd serve` find it; with none there they take the vLLM path, as before. `GLYD_ENGINE=PATH` still names another engine.

- A Nemotron-H config that lists the layers of its multi-token-prediction head (`mtp_layers_block_type`, as Nemotron 3.5 Lightning's does) is read: `fit` plans it and `serve` loads it, the head's `mtp.*` tensors left unread as before. The head's draft layers do not change the model's own logits. Before, `fit` exited 3 and `serve` stopped at once with "config key mtp_layers_block_type is not understood by the description builder", a model v0.34.2 served.
- On Windows a model in a local directory is named by the directory's name in the engine's words (a refusal names `glm`, not the whole path), as on Linux and macOS; `bench --report` names its files with `/` on every system.
- Muse Spark's residual gates compute as transformers' do: the gate's two factors in fp32 (they were rounded to bf16) and the gated add rounded to bf16 once (it was rounded three times), on the GPU and in the CPU reference; a gate stored in fp32 is read (it was refused).
- Muse Spark's config reads as transformers reads it, in the engine and in its CPU reference alike: an absent `final_logit_softcapping` is 20 (it meant no soft-cap, which also dropped the output multiplier), an absent `rms_norm_eps` 1e-5 (it was 1e-6), and the other numbers transformers' defaults; a null value, or a soft-cap or gate temperature of 0, is refused by name. A Muse Spark checkpoint with a `quantization_config` (such as ModelOpt's NVFP4) is refused in words that name its format, not half read. Its release's audio and vision towers are named as the parts the text model does not read.
- Kimi-K3's depth mix scores its sources with the config's `rms_norm_eps`, as vLLM does (it was 1e-5 whatever the config said; Kimi-K3 and K3.1 give 1e-5, so their output is unchanged).
- A GLM latent attention's indexer computes its head weights in fp32 on the GPU and scores with them unrounded, as transformers keeps GLM-5.3's `weights_proj` in float32 and as the CPU reference of the layer kind does; they were rounded to bf16, which took near ties of the pools' scores the other way. Every family whose latent attention has an indexer of its own (GLM-5.3, GLM-5.3-Flash, Kimi-K3's sparse layers) takes it; the unweighted indexer and DeepSeek-V4's are unchanged. `kindcheck` holds each such indexer's head weights and picks to the reference's fp32 weights, and `logitsmodel glm-dsa DIR --ties` makes a random GLM-5.3 whose picks the head weights decide. Part of #121.
- A GLM config that asks for a form the engine does not compute is refused, the key and the value the engine runs named: `rope_interleave` or `indexer_rope_interleave` false where the model has a rotary, `index_kpool_compress` or `index_kpool_always_select_tail` false where it has pools. They were read and the interleaved, gated form computed whatever they said. Part of #121.
- Keys a GLM or DeepSeek-V4 config leaves out take transformers' defaults: GLM-5.3-Flash's pools of 16, the forget gate's lower bound of -5 by transformers' rule (no bound, the softplus decay, only where the config says null), the first three layers dense where neither `mlp_layer_types` nor `first_k_dense_replace` is given; DeepSeek-V4's routed weights times 1.5, its SwiGLU clamp at 10 and its first three layers routed by the token. Every release sets these keys: no released model's description changes. Part of #121.
- A DeepSeek-V4 layer that compresses by 1 is refused in words (it was described as DeepSeek-V4.1's compressor of a token), and a DeepSeek-V4.1 sharing layout the engine does not describe is refused when the model is described, naming the layer and its source, where an index source that keeps no entries took its keys from a kv source that keeps none and failed only when run. Part of #121.
- The Qwen3.5 layout (dense or with experts) and Qwen3.8-Flash-Next read a config the way transformers does, or refuse it in words. A config that gives no `partial_rotary_factor` rotates a quarter of the head (the layout with experts rotated all of it), and a top-level `partial_rotary_factor` or `rope_theta` that `rope_parameters` lacks is read (10,000 where none is given). A config that gives no `head_dim` has heads of 256 (the dense reader took the hidden size over the heads), one that gives no `layer_types` has a full attention at every `full_attention_interval`-th layer, and one with experts that gives no `shared_expert_intermediate_size`, `moe_intermediate_size`, `num_experts_per_tok` or `num_experts` has 512, 512, 8 and 256 (a missing shared-expert width meant no shared expert). A rope that scales its frequencies (yarn, linear and the rest) and a linear-attention output gate that is not the SiLU are refused with experts too, in the dense reader's words ("rope of type yarn, which the engine does not run"); the layout with experts ran the plain rotary and the SiLU gate whatever the config said. No released config's description or plan changes. Part of #121.
- Starlings' download no longer holds a GPU library: a CUDA build of the engine loads none, and the engine bundles of the release hold none, so `scripts/package-beta.sh` takes `glyd-engine` and `LICENSE` from an unpacked engine bundle alone (it names what is missing, and what starlings must be) and `install.sh` installs starlings and glyd-engine. `starlings up` still passes a library named by `--gpu-lib`, or found beside it, to the engine as `GLYD_GPU_LIB`. The site's workflow now builds on a change to any file its generators read (`plan.rs`, `runtime/config.rs`, `runtime/describe.rs` were missing, and `glyd-engine/Cargo.toml` from the pull-request list). Part of #121.
- FP8 matrices on an A100, H100 or B200 (layout H): a pack whose patches are plain (the default there) now writes every byte of its core. A plain patch keeps its fourth row block in var, and the pack left the last 1,024 bytes of each patch's 7,168 unwritten; the products for 2 to 64 rows copy a row block's bytes whole, so they read those bytes (never decoded: no product's sum used them, and every logit is the same bits as before), and the expert cache's host copy of a layer's experts held whatever device memory had been there. The pack writes zeros there now, once when the model loads; the products are unchanged. Part of #121.
- On a machine with several GPUs, the engine makes its own GPU current on the thread it works on at every reply and every scheduler round, and a look at any GPU (its free memory, the report after a load, `/v1/glyd/info`, the costs object) leaves the thread's GPU as it was: a model on a GPU other than the first no longer relies on nothing having looked at another GPU on its thread since the load. Part of #121.
- `/v1/glyd/info`'s `costs.device` now names the GPU the model is served on, not the machine's first.
- `usercheck --ctx plan` loads the model on the GPU its plan names and holds that GPU's memory to the plan. It loaded it on the first GPU and read the first GPU's memory, so on two GPUs a plan of the second read 0 MiB taken and then failed with "invalid resource handle".
- `fit`, `run` and `serve` plan with the same free memory of the GPU. The first command on a GPU measures its memory's and link's rates, and that left the engine's code and a stream in the GPU's context: `fit` read the free memory before measuring, `run` and `serve` after, so their plans said 39.1 and 39.0 GiB free of the same A100 (28 MiB apart on an RTX A6000 even with the code unloaded: what a context keeps once a kernel ran in it). The measurement now runs in a context of its own, destroyed after it.
- `qwenserve` with no `--gpus` plans on every GPU of the machine and takes the one with the most room for the model whole, the GPU `fit` and `serve` plan the pack on. It took GPU 0 alone, so on two equal cards `fit` planned the codes pack on GPU 1 and `qwenserve` on GPU 0. `--gpus` and `--split` are as before (`--split` with no GPUs named is GPU 0's, refused for a cut).
- The guide's models page builds again (`scripts/build_site.sh`, the Pages workflow): `scripts/gen_models.py` had stopped on the levels table's quality bar and the reworked family table, and read neither field order nor line breaks. It now reads `levels.rs`, `support.rs` and `machine.rs` as Rust literals, by field name, and says what it could not read. The page's words follow the tables: the plain dense kind is told by model type (`llama`, `mistral`, `qwen2`, `qwen3`), the context limit is the families' own (`max_ctx`), the driver line names the CUDA 12 kernels' drivers (535, 570 for Blackwell), the example refusal is read from the GLM-5.3-Flash row, and the claim that Windows and macOS are not built or tested is gone. `scripts/gen_reference.py` takes an output folder. `scripts/check_tree.sh` (the Tree size job, every pull request) now runs both generators into a temporary folder, so a refactor they cannot read fails there and not only on the Pages build. Part of #121.
- `glyd-engine pack` and `glyd ship` save a model only at a level its family runs, and refuse any other level with the same words `glyd run` gives. GLM-5.3-Flash runs at penguin and hummingbird, so its kestrel, linnet, wren and three-bit saves are now refused: nothing loaded them, and their kv_b was in the earlier engine's form. Kimi-K3, GLM-5.3, DeepSeek-V4, Muse Spark and Qwen3.8-Flash-Next were already refused at the lossy levels, but by the packer's list of architectures; they now get the same words as `glyd run`. Part of #239.
- Internal: the lossy levels of Gemma 4, the Qwen3.5 layout and the Nemotron-H layout are read by one reader of the model's description, not three readers of their typed configs. It reads the weights by kind at the level, the sequence's rings and states, and the experts and their cache. Each family's row in the support table gives what the description does not: its prompt chunk, its page, its draft model, the layouts its loader packs in, and its config's own checks. The planner and the command line name no family outside a short list that a test holds, each line with its reason.
- Gemma 4's planned weights at its lossy levels count the q and k norms of its sliding layers at their own head width, 40 KB less for gemma-4-12B than before.
- The Nemotron-H layout's description now records its tensors' shapes, as the other families' do.
- `glyd run`, `serve` and `preflight` take the default level of a model from its config's row, never from its name. A Gemma 4 name whose config cannot be read now gets the refusal that says why (the Hub's, for a gated repo), before anything is downloaded.
- `glyd preflight` of a model not yet downloaded, larger than its GPUs, whose row keeps its experts in the computer's memory: the experts' share comes from its config's shape for every such family. Before, a fixed 93% applied to Kimi-K3 alone.
- Part of #239.
- The engine's own recorded bits (the pins of `logitscheck`, `glyd-engine/tests/logits/CASE.KEY[.LEVEL].json.gz`, and the Hummingbird digests of `packcheck --engine`, `tests/packs/nemotron-h-hb.KEY.json.gz`) are keyed by what makes those bits on a GPU: its compute capability, the words of its name the kernel choices read, and its SM count, which sizes the products' blocks and K splits (`sm89-geforce-80sm` for an RTX 4080 SUPER, `sm89-l4-58sm` for an L4, `sm86-a10-72sm` for an A10). Before, they were keyed by the compute capability alone, so an L4 was held to the bits of the RTX 4080 SUPER, whose GeForce-only stream-K kernels it does not run, and failed. The existing pins keep their recorded rows under the new names; the L4's are recorded. A GPU with no pin of its key says so and how to record one; a case it leaves with nothing compared still fails. `logitsrecord --out DIR` names a lossy level's pin `CASE.KEY.LEVEL.json.gz`. Part of #121.
- Internal: `glyd-engine pack` makes every family's save plan from the model's description: each block's matrices by its layer kind, the tensors it keeps by their roles, and the few ways a family's published saves differ (Gemma 4's layer by layer, GLM-5.3-Flash's F32 tensors kept, Nemotron-H's six-bit matrices beside four-bit experts at wren) read from the family's row of the table of families. Every save it wrote before is the same bytes, at every level. A Gemma 4 with layers that share keys and values, refused before, now packs. Part of #136.
- Ibis's server (`qwenserve`, `tools/serve.sh`) serves its three modes as v0.34.2 did. `--hi` puts the attention layers' own matrices and the LM head at its layout again (five bits beside the four of fast mode when it is not given, six in precise and best mode); since the old engine went it was accepted and ignored, so fast mode ran them at four bits. `--no-side` (best mode) serves the pack's own experts again, and `--side A,B` names sidecars; before, best mode took a sidecar where its pack had one. The plan counts the second layout's bytes and opens the sidecars the server opens. The server prints its mode, sidecars and layouts after its plan.
- The chat page's Monitor shows the experts kept on the GPU again (`/v1/glyd/status`'s `places`: the plan's places a layer and their GB), as v0.34.2's did; since the old engine went it showed none.
- `qwenserve` refuses any flag it does not read, in words. v0.34.2's settings of its own engine (`--draft-min-p`, `--skip-rank`, `--cache-gb` and the rest) say what holds their place now. Before, they were ignored. Part of #140.
- The AMD development build (GLYD_HIP=1) passes clippy again: the launch configuration of NVIDIA's cluster launches is compiled only where they are (three unused items failed `-D warnings` under `cfg(glyd_hip)`).
- `glyd-engine usercheck --ref` (development builds) now continues each of its prompts with the CPU `Ref` backend's own tokens, given to the scheduler in the place of the engine's (teacher forcing, as `logitscheck`'s fixed tokens), so every row the GPU serves at many users is held to `Ref`'s row at the same inputs. `--floor` measures the test model's own noise floor beside each sequence: every prompt served again alone (the GPU against itself, its sums in another order), judged by the same rule at a tenth of the bound. `Ref` holds a checkpoint's bf16 weights as stored (half the bytes, the same bits; a tied head once), and its exp, log, tanh, pow, sin and cos are the `libm` crate's, so it makes the same bits on every computer. `usercheck --ref --record FILE` writes the reference's rows of a model on any computer with no GPU, and `usercheck --ref-from FILE` holds a GPU run to them; a file of other weights, level, prompts or reference version fails in words. The M2 gate's `--ref-dir DIR` takes such files for models the gate machine's memory does not hold. `kindcheck --sequence --tokens` and `floortrace --sequence --chunk` take one served sequence's tokens. The random test models of the dense Qwen3.5 layout and Gemma 4 are drawn with smaller heads, which brings their noise floors within a tenth of the bound; their fixtures are recorded again. Part of #121.
- Internal: `run`, `serve`, `fit` and `pack` parse a model's config.json once. The planner's parse is now the loaders': the dynamic route's `open_plan` and every stage loader (DeepSeek-V4, Nemotron-H, GLM-5.3, Kimi-K3, Muse Spark, Qwen3.8-Flash-Next, the Qwen3.5 layout), the lossy levels' loaders, the family readers, the description, the images and the tokenizer's end tokens take it where each read and parsed the file again (a `run` parsed it 4 to 8 times). The packer reads a GLM-5.3-Flash release's config once too, where its keys do not parse. No plan, refusal or load changes. A test counts the parses of every family's random model on each path. Part of #136.
- The lossy levels (kestrel, linnet, wren) of the Qwen3.5 layout, dense or with experts, now cut a model's layers into stages over the GPUs of one machine where one GPU does not hold it, by the same rule penguin's dynamic route cuts with: each layer's bytes at the level with its share of one sequence, each GPU's room its free memory less the reserve and the engine's work, a stage only where one may begin. Every expert stays on the GPUs where they hold them all; otherwise the experts go to the computer's memory and each stage gets its own places of them, by the one expert-cache rule. `fit`, `run` and `serve` print and load the same plan. Stages hold one sequence at a time, as penguin's do. `--split CUTS --devices GPUS` cuts where it says. A cut that is not inside the layers, a GPU that is not there, or a GPU whose stages take more than its room is refused in words. Before, these levels planned one GPU and refused the rest.
- Qwen3.8-2.4T-A95B on eight H100s now plans at kestrel, linnet and wren: its layers in stages over the eight GPUs, its experts in the computer's memory, places of them on each GPU. Before, each of these levels was refused for needing 88.6 to 121.5 GiB of one GPU. Penguin is still refused: the experts, held lossless, take 3,444.5 GiB and the machine has 1,800 GiB. Qwen3.8-27B at kestrel on two RTX 3090s now plans in two stages, where before one GPU refused it.
- Each stage loads its layers' packs on its own GPU through the Qwen3.5 layout's stage loader, the one penguin's split uses, and the residual is handed over between them. A plan's layout is the one its stages load: a lossy plan's block layout, or penguin's 12-bit or tiered layout.
- On a machine with several GPUs, a model planned on one of them no longer fails at its first reply with "invalid resource handle". After a load, the report of what it took looks at every GPU, and that switched the loading thread's GPU context to another GPU. The thread's context is now kept as it was.
- `tiercheck --split CUTS --devices GPUS` checks the expert cache in stages, each stage with its own cache, against every expert on one GPU. `splitcheck --dir DIR` checks a model made before. `logitsmodel qwen35moe DIR --real --widths FILE` takes another release's widths (its config.json or its recorded header), such as Qwen3.8-2.4T-A95B's, in place of Qwen3.5-35B-A3B's. Part of #333.
- Ibis's server (`qwenserve`, `tools/serve.sh`) loads Qwen3.8-Flash-Next by its plan, the same rule as `glyd run` and `glyd serve` of a codes pack: the users' keys, values and states at the context first, then the engine's work, then the expert cache's places. It prints the plan before it loads (`Plan: ...`) and what the load took against it. A context or a number of users the GPU does not hold is refused in the planner's words, with the most users that fit. `--gpus 0,1` cuts the layers by the plan, `--split` and `--places` are held or refused, and a GPU named twice no longer needs `--places`. Before, the server sized its expert cache and its pools from the GPU's free memory at the load. Only development checks size from free memory now, and they say so.
- Every expert cache is planned by one rule, the codes pack's included: `glyd run` and `glyd serve` of Qwen3.8-Flash-Next at the hummingbird level plan its places by the rule every other expert cache takes. Its places are those of the pack's sidecar, as the loader holds them. A computer whose memory holds less than a token's experts in every layer is refused in words. Before, the codes pack had a planner of its own.
- `fit` counts the tables read by rows (DeepSeek-V4.1's Engram tables, Qwen3.8-Flash-Next's n-gram tables) apart from the active parameters: a token reads a few rows of each. DeepSeek-V4.1-Flash now shows "762.8B parameters (196.6B of them tables a token reads a few rows of), 31.1B active", where it said 227.7B active, and Qwen3.8-Flash-Next "179.6B parameters (51.2B of them tables ...), 9.9B active", where it counted its tables as active too. The figures of models without such tables are unchanged.
- No 8-row bound: Ibis's server takes 1 to 64 users (`GLYD_USERS`), as many as its plan holds on the card, and a scheduler on pages runs the users its caller gives, up to 64 a step, as one on slots does. A request's `n` is bounded by the request's own limit, 64 sequences in all (`max_choices` in `/v1/glyd/info`); choices past the users the server runs at once wait their turn. Before, all three stopped at 8.
- `fit --users N` says when its plan holds fewer users at once than asked: a model whose layers are in stages over GPUs runs one sequence at a time. Before, the plan's text said nothing of the users it did not hold. Part of #239 and #333.
- A refusal for the computer's memory names the hummingbird level only for a model that has one (GLM-5.3, DeepSeek-V4.1 and Qwen3.8-2.4T-A95B were pointed at a level they do not run), and the plain dense refusal says its figure is all the users' ("for 4 users at 4096 tokens of context"), where it read as each user's. DeepSeek-V4.1's recorded plans are the planner's with its layers cut over GPUs: planned on eight H100s, refused with the experts' bytes on one GPU.
- DeepSeek-V4.1 runs with its release's quantizations of its activations, as DeepSeek-V4 already did with its own: every quantized product's input rounded to FP8 in blocks of 32 at power-of-two scales (the attention's and the experts', Engram's rows, the experts' activations, the attention's output before its grouped low rank), the window's key FP8 in 32s and the compressed entries FP4 in 16s at FP8 scales after their rotary, and the indexer's queries and keys FP4 in 32s without a rotation; DSpark's drafter the same. Which form a model takes follows from the FP8 blocks its config names (128: DeepSeek-V4's; 32: V4.1's); `GLYD_V4_SIM=0` still turns them off. `logitscheck deepseek-v41` now holds each of these operations to the CPU's bit for bit and prints the whole model against the kinds' reference with the same quantizations; `draftcheck deepseek-v41 --sim` runs. Part of #333.
- The random models at the releases' widths that the expert cache's checks use (`kimirandom --real`, `dsv4random --real`, `logitsmodel qwen35moe --real`) are drawn for width, not depth: a cut is the fewest layers that hold two blocks of experts (Kimi-K3 with its latent attention as the last of a short cut, the Qwen3.5 layout's short cut with both kinds of attention), the head draws logits of an RMS about 0.5 as GLM-5.3's and Kimi-K3's random models do, and Kimi-K3's release width takes the small model's conditioned draw (its decisive router, the depth mix, values and decay as drawn there). On them `storecheck --floor` holds within a tenth of the kind's bound and every host mode of the expert cache (cpu, split, auto, and with the decode calls planned on the GPU) within the kind's bound at 1, 8 and 32 rows. `storecheck` holds DeepSeek-V4 with the release's simulated quantizations in three parts, as its logits case does: every judged line without them, the quantizing operations bit for bit, the whole model with them printed as INFO. The first router choice apart in a row's history now prints the routers' inputs there, layer by layer. The second Qwen3.8-Flash-Next random case (`qwen4x-s2`) draws its Gated DeltaNet's decay as the family initializes it, so that its kernels' check holds at a prompt of 8 rows too. Part of #327.
- `rangecheck --workers` runs on a random model made with `logitsmodel CASE DIR --servable` (its tokenizer spells the text the check sends) and holds the range workers' seeded sampled runs to one GPU's scheduler's reply to the same request: three kinds (a temperature with top-p and top-k, a flat top-p whose cut lies past the GPU's candidates, a top-k of 200 with top-p and min-p), each with the rows' body asked for and without, every token, every row and every reply's `logit` the same to the bit, with one session and two. A worker's `status` now says its `draws` (`from_gpu`, `read_row`): the last worker's sampled tokens are all drawn from what its GPU made of the row, none by reading it; a repetition penalty is refused with the session as it was. Part of #138.
- `glyd-engine usercheck --ref --dir MODEL` (development builds) holds a real model's logits at many users to the CPU `Ref` backend: the model in a Hub directory (or a Hub id in the cache) on the GPU at the level asked, N prompts asked at once through the one scheduler so that their rows share the decode steps, and every row of logits a token was chosen from (the prompt's last position and each decode step) held to `Ref` running the model's description on the same weights, row by row. At the lossless level it is the layer kinds' bound (KL mean 1e-4, max 2.5e-4, the best token at 85% of the rows with a clear lead), on the run's own choices of experts: the reference takes each row's choices, and a choice apart from the reference's own must be a near tie on the engine's own input. At a lossy level it is the level's threshold. The last line says how many rows were held and the worst row's KL. The M2 gate's `logits-vs-ref` step runs it with `--engine`, so it is no longer a standing `SKIP`. The reference's products now split their rows over the computer's cores, four rows at a time a core, each row's sum the same terms in the same order (the same bits): about 7 to 9 times faster on a 10-core Mac. Part of #121.
- Internal: one planning rule. The lossy levels of Gemma 4, the Qwen3.5 layout and the Nemotron-H layout are planned by one function that reads what the model's description says: its weights at the level, a sequence's states and sliding rings, a token's keys and values, its draft model, and its experts. Gemma 4's own planner is gone. Every expert cache, on every route, is planned by one rule: every user's context first, the engine's work next, and the places get what is left. This covers a release's experts, a hummingbird directory, Kimi-K3's packed experts with every layer across the GPUs, and the lossy levels' experts in the computer's memory. The Nemotron-H and Kimi-K3 planners of their own are deleted.
- The Qwen3.5 layout with experts at kestrel, linnet and wren now keeps its experts in the computer's memory, with a cache of them on the GPU, where the GPU does not hold the model whole, as the Nemotron-H layout's lossy levels do. `--expert-cache` and `--host-memory` work there too. Before, these levels refused such a model. Qwen3.5-35B-A3B at wren on an RTX 4080 SUPER now plans 168 places a layer of 256, with 16.9 GiB of experts in memory. Qwen3.8-2.4T-A95B at wren still needs about 89 GiB of one GPU with its experts in memory, so one H100 still refuses it, now with that figure.
- A release's bf16 experts in the expert cache (Qwen3.5 layout, Muse Spark) are counted as the cache holds them, in the lossless tiered layout, at a bf16 matrix's share: in the places on the GPU and in the computer's memory. Before, they were counted at the release's bytes, more than is held. Qwen3.8-2.4T-A95B's experts take 3,180 GiB of memory (3,445 GiB on an HBM GPU), not 4,416.
- The planner's entry points take the model's config.json parsed once (`fit`, `run`, `serve`, `preflight`, `prepare` and `fetch`), not its text. A command parses the file once and passes the result to the family, the level, the plan, the refusals and the cost profile in `/v1/glyd/info`.
- A Gemma 4 refusal for `--users N` no longer says "for each of N users": the figure it gives is one user's, since the server holds fewer users where the GPU holds fewer.
- `--expert-cache` and `--host-memory` are refused for a Gemma 4 model, which has no experts to keep in the computer's memory, as they are for the other models without experts. Before, they were ignored.
- `run`, `serve` and `fit` size an engine's pools and an expert cache's places only by the plan. An engine that no plan sized takes the GPU's free memory only where a development check says so. Every product path, Ibis's server (`qwenserve`) too, loads by its plan; anywhere else an engine no plan sized is refused in words, never sized silently.
- The recorded plans now include `fit` of GLM-5.3, Qwen3.8-2.4T-A95B, Kimi-K3.1-Pro and DeepSeek-V4.1-Flash, from their published headers, on an RTX 4080 SUPER, an L4, an H100 and eight H100s. Part of #136, #232 and #239.
- `benchmarks/gates/m2-gate.sh` runs the M2 gate on an RTX 4080 SUPER or an L4 from the pinned list `m2-models.txt`: for each row, level and context the planner's plan for 64 users, then `serve --users 64` with 64 streaming requests at once (each must end with its tokens; `/v1/glyd/info` and `/stats` must say 64 at once, with nothing sent back for room) and the server's memory against the printed plan; a model no one GPU holds must be refused (exit 3, a few lines). `--plan-only --machine PRESET` asks the planner alone, with no GPU. The checks other runs measured (`parity-kimi-k3`, `parity-deepseek-v4`, `parity-glm-5.3`, `bench-no-regression`, `packs-since-v0.29`) are read from `--ext`; the logits against the CPU `Ref` backend are `glyd-engine usercheck --ref` of the `--engine` build, a `SKIP` without it, which keeps the gate red. `scripts/check_gate_docs.py` now checks both gate scripts against their guide pages (`docs/guide/src/gate-m2.md` is the M2 page). Part of #121.
- A sampled token's row of logits is no longer read on the host in any case where the GPU makes the row. A draw weighs each token by exp((logit - largest) / temperature) as a whole number of 2^-40 (the same float operations on the host and on the GPU), so every sum a draw takes is the same in any order: where a top-p or a min-p cut, a top-k above 64, or the draw's point lies past the 64 largest logits, the GPU gives the weights and the tokens of ranges of the row in the draw's order (a few queries of 7 KB and at most 4,096 tokens), never the row. The draw is the one the host makes from the whole row, seed for seed, also for a flat row whose nucleus is thousands of tokens. Min-p is now a floor on the quotient (logit - largest) / temperature (ln min-p), as before up to its last bit; a token the bias names twice takes its last bias, as the server's JSON does.
- A model cut into stages across GPUs draws on its last stage's GPU, and a model with every layer across GPUs on its first, as one GPU does (their rows were always read on the host); drafted tokens checked with a sampler (a draft model or a draft head, on one GPU or across stages) are checked from the drafted rows' candidates on the GPU. The rows a step's draws see are made with the engine's head rows, a named part of the dynamic route's planned work.
- Served log-probabilities of several requests at once are each request's alone: a step whose rows ran one after another gave every row past the first another row's largest logit. `glyd-engine samplecheck CASE` now holds every request's log-probabilities at once to its own alone, fails on any row read on the host, and with `--split CUT` or `--tp A,B` holds each request on the stages or across GPUs to one GPU's reply to the bit; `topkcheck` holds the GPU's weights of every float to the host's and each draw's query to the host's bit for bit; `draftcheck` drafts with a sampler against the host's draws. Part of #138.
- DeepSeek-V4.1 plans and runs beyond one GPU. Its experts go to the expert cache as released (FP4, as DeepSeek-V4's) where the GPUs do not hold them, every one in the computer's memory. Its layers are cut over several GPUs: a stage begins only where no later layer reads a compressed part (entries, picks, candidate blocks) of a layer before it, and lagged mHC's weights are handed to the next stage with the streams. Engram's tables are read by rows on the host as the release stores them (FP8 rows with a power-of-two scale a run of 32, decoded to the bits the GPU's load made), so none of their 189 GiB is GPU memory. `fit` of DeepSeek-V4.1-Flash-1017 on eight H100s now plans it (three stages cut before layers 14 and 20, a 185.6 GiB cache of experts on the GPUs, all 268.9 GiB of them in the computer's memory) where it asked for 652.2 GiB on one GPU; a computer with too little memory for the experts is refused with the numbers. Part of #333.
- Engram's compressed vocabulary is made from the model's tokenizer, as the release's inference code makes it (NFKC, NFD, accents stripped, lowercased, whitespace runs one space, stripped; a byte piece of a character keyed by its name), where the model's directory has no map of its own: the release's tokenizer makes the 99,092 ids its config names. A tokenizer that makes another count is refused in words, as every hash multiplier is made from it. Part of #333.
- `glyd-engine storecheck --floor` (development builds) holds a random draw to its own noise floor before it judges the expert cache's host modes: the reference against itself with its experts' sums split over K on the GPU, the rows with no router choice apart within a tenth of the kind's bound and at least half of the rows judged so; a draw past it fails the check, as it judges no path that is not the GPU's bit for bit. `--pairs` compares each pair the CPU computes with the GPU's from the same inputs, and the CPU's FP4 pairs replayed in the order of an A10's tensor cores (mma.sync bf16: blocks of eight products fused with the accumulator, 24 bits below the largest exponent, rounded toward zero, measured on 2,560,000 outputs) against the GPU's bit for bit. `glyd-engine floortrace` shows, layer by layer, where a draw amplifies such a reordering. Row histories now hold DeepSeek-V4's indexer picks and the pooled indexer's picks of rows that decode together. Part of #327.
- A layer's experts stacked in one tensor a matrix (`mlp.experts.gate_up_proj`, `mlp.experts.down_proj`: transformers' form, the one Qwen3.8-2.4T-A95B is released in) are read an expert at a time, each expert's rows by their range of the file alone, by the Moe kind's block (resident and in the expert cache, at penguin and at kestrel, linnet and wren), the lossy route's packer and the hummingbird packer: no reader holds a stack's bf16 whole. The lossless stack's pack, the cache's places and every save are the bytes the same weights stored one tensor an expert give; a planned save may read a linear's member from rows of a tensor (`{"tensor", "rows"}` in its "from").
- `serve --users N` of a model whose experts do not fit the GPU (its experts in the computer's memory, a cache of them on the GPU) plans every user's keys, values and states first, at the context, as the server's pools take them. The engine's work comes next, and the expert cache gets the places that are left. Before, such a plan counted one sequence, and the cache's places filled the rest of the GPU. On an A10, `serve` of a 30 GB DeepSeek-V4 and a 26 GB Qwen3.5-layout model with experts then refused to start ("their pools hold 0 blocks") although `--users 8` was asked; they, a 37 GB Kimi-K3 and a 31 GB GLM-5.3-Flash in FP8 now serve 8 users at once on it. If the users do not fit beside a token's experts in every layer, the plan is refused with the figures and the number of users that fit. `glyd fit MODEL --users N` shows the same plan.
- The expert caches of a release's experts, of a hummingbird directory and of Kimi-K3's packed experts are planned by one rule. Kimi-K3's plan now reports its cache's places and memory too, as the others did.
- The hummingbird level of a model whose experts come from a codes pack counts its users the same way. Served to 4 users on an RTX 4080 SUPER, Qwen3.8-Flash-Next's plan gives the sequences 2.32 GB instead of 1.50 GB (each user's states are copied at its mark and at block boundaries) and keeps 50 places a layer instead of 59. A run's one sequence is counted with its rings at the rows the loader makes (348 MB instead of 376 MB at 8,192 tokens).
- `glyd-engine usercheck CASE --dir DIR --ctx plan --users N` loads the model in DIR as `serve --users N` plans it and holds its GPU memory and its users to that plan. `kimirandom --real` and `glmrandom` take `--servable`.
- `serve`'s ready line no longer says "one user at a time" before the line that says how many users the server holds. Part of #232 and #239.
- The lossless 12-bit KV pages are planned and served by attention kind on every route of the executor, not for Gemma 4 and the plain dense kind alone. A server's plan (`serve`, or `fit --users`) with `GLYD_KV=lossless` takes them wherever the model's description has rings in pools that the pages take: heads of 128, 256 or 512 channels, and latent attention's one stream. Heads of 64 and the compressed attention's entries stay bf16. The rule is the one-GPU paths' rule: the pages are taken only where they reserve no more than bf16 for the plan's users, each holding the whole context, or where bf16 does not fit and they do. On the dynamic route (the Qwen3.5 layout at penguin, Kimi-K3, GLM-5.3-Flash, GLM-5.3 and every other family there), the sequences are counted by the executor's own rule, with what the pages spend once. The Qwen3.5 layout's and Nemotron-H's lossy levels take them the same way. At the releases' shapes, 32 users at 8,192 tokens reserve less in 12-bit pages than in bf16: Qwen3.8-27B 23.66 GB against 27.53 GB, Kimi-K3 35.21 GB against 36.02 GB, and GLM-5.3-Flash 13.76 GB against 14.33 GB. One user at the context reserves more and stays bf16. The loader makes the model's 12-bit tables on its first run and keeps them, as for Gemma 4. `run`, `serve` and `fit` print the format, and `/v1/glyd/info` reports it. `run` answers one prompt at a time and keeps bf16. Gemma 4's server now takes the pages wherever it has no draft model, also without `--no-draft`, and `fit --users` plans them as `serve` does. Part of #332.
- Glyd's own release of Qwen3.8-Flash-Next loads again on the executor, as it did in 0.34.2. Its `model/` directory is slim: the routed experts are only in the pack beside it, and the n-gram table is stored at 4 bits (NF4 codes and a bf16 scale a row, 26 GB in place of 102 GB). A table read by rows on the host may now be stored that way under any description (`X.q4` beside `X.weight`); its rows are decoded as they are gathered, to the same bits 0.34.2 staged, and a table forced onto the GPU holds the bf16 it decodes to. A loader's check takes a checkpoint that holds none of its routed experts when a codes pack serves them, and says so in words where a level would read them from the checkpoint. The planner counts the table at the bytes it is stored in: `fit` of the release on an RTX 4080 SUPER now plans 72 places a layer for the precise-v2 experts (54 best-v2, 108 fast) and on an L4 154 (116, 231), with 25.6 GiB of tables read from the files, where it counted the 4-bit table as GPU memory and refused. `tools/serve.sh`, `run`, `serve` and `fit` take the release's directory: `run DIR/model:hummingbird --pack DIR/precise-v2` names a pack kept beside `model/`, as the download keeps it (before, `run` read only `DIR/pack`). Part of #140.
- The CUDA backend implements the layer-kind seam for every kind the executor runs: attention (sliding, shared keys and values, pooled indexer), latent and compressed attention, Gated DeltaNet, Kimi delta attention, Mamba-2, the MLP, the mixture of experts and the n-gram embedding, plus the norms and residual rules around them, the embedding and the head (`runtime::cuda`). Each kind's entry point runs the executor's own operations through the one function the executor runs them through, so a check through the seam and a served step launch the same kernels. `kindcheck` now runs every kind through these entry points and also holds the embedding and the head to the reference. The f32 MLP spike (`seamcheck`) is gone. Part of #135.
- A model cut into stages across GPUs serves the log-probabilities one GPU serves, to the bit: the last stage makes the step's largest logits and the sum of the row's exponentials on its GPU with the kernels one GPU's step uses, where the scheduler had read the row and summed it on the host (about 1e-8 apart). `splitcheck` compares each served token's log-probabilities between the two.
- DeepSeek's DSpark drafters draft on the executor, as block draft heads of the one draft-head operation (`lower::draft_head`): every DeepSeek release of V4 and V4.1 ships one. The head's layers are the model's own lowering of its window-only compressed attention and experts; the model taps its target layers' inputs (after an n-gram block before them), and the head keeps each layer's keys of main_x in its window; a block of the last token and its noise tokens runs in one pass whose rows see each other, then the Markov head's bias, one draft after another. The compressed attention verifies drafted tokens and goes back to the ones kept: its window and entries are written again before a row reads them, and its compressors' open windows are pooled again over the kept rows, across their blocks' boundaries; any model of that attention can draft. `draftcheck deepseek-v4` and `deepseek-v41` hold the drafted output to the model alone bit for bit and the head to the kinds' CPU reference on its own choices, and say the random heads' acceptance; `usercheck CASE --draft K` holds the replies through the scheduler with drafting to the model's own. Part of #333.
- Qwen3.8-Flash-Next's mixture-of-experts layers are the Moe kind's block, made by the one expert loader from the layer kind and its roles' tensors, as Kimi-K3's, GLM-5.3-Flash's and Nemotron-H's are; the family's own block of experts is gone. A codes pack's experts (the release's precise, best and fast packs: codebook rows of two, three and four bits, ternary, and format q's rows of two, three and four bits, each expert its own format) are the kind's hummingbird level, on the GPU or in the expert cache with every expert in the computer's memory. `glyd run DIR:hummingbird` and `fit` take the family from the codes pack beside its weights (`DIR/pack`), and `fit` of the release at the hummingbird level plans an RTX 4080 SUPER and an L4 with its experts in the computer's memory and a share of them on the GPU. Part of #140.
- `glyd-engine storecheck` (development builds) runs batched decode through the expert cache at 1, 8 and 32 rows against the same calls with every expert on the GPU, or against the cache in copy mode planned on the CPU for a model larger than the GPU: the logits bit for bit where the CPU computed no pair, else on the run's own router choices at the kind's bound; each decode step's bytes read from host memory for its misses within 2% of the distinct missed experts' bytes; each decode step one CUDA graph where the plan is on the GPU, and the reason where it is not. Part of #327.
- `logitsmodel qwen35moe DIR --real --layers L --experts E` makes the Qwen3.5 layout with experts at its release's width, and `dsv4random --servable` writes a tokenizer and chat template so that `serve` answers on it.
- A prompt chunk of more than 64 tokens through the expert cache's streaming prefill (Qwen3.8-Flash-Next's codebook experts) gives the same bits every run:
  each pair's row is written once at its place in the router's order and each token's rows are summed in that order, where before the experts' products
  were added into the tokens' rows with atomic adds in whatever order the GPU ran them. Which experts the host computes beside the GPU is the call's plan
  alone, no longer moved by the calls' measured times. A long prompt, and every image prompt, read the same logits on one GPU and across GPUs.
- Images on a model cut across GPUs are read again (`qwenserve --gpus 0,1`, `glyd run --split`, `serve`): the first stage runs the vision tower, every
  stage turns its rows by the images' positions, and the replies are one GPU's to the bit. `visioncheck repeat` holds an image prompt and a long text
  prompt to one GPU's first pass on one GPU, on a split and with the experts streamed instead of held. Part of #140.
- `fit` counts the parameters of a model whose routed experts are 4-bit as the release holds them: Kimi-K3.1-Pro is 2,780 billion (it printed 780), DeepSeek-V4-Flash 304 billion (165) and DeepSeek-V4.1-Flash 763 billion (508). Before, the experts' packed bytes were counted at the 16 or 8 bits of the rest of the model, and V4.1's `expert_dtype` in its `quantization_config` was not read.
- `fit` and `run` refuse a GLM-5.3 split asked for at a layer that takes the indexer picks of another stage's layer (`--split 7`, where layer 6 has the indexer of its own), in the loader's words: "a latent attention model: layer 7 takes the picks of a layer of another stage: a split must keep them together". Before, `run` printed its plan and the loader refused it only then; the layers a stage may begin at are the ones whose indexer is their own, read from the model's description.
- Kimi-K3.1-Pro (2026-11-02) is described from its config's keys: the layout is read by its text model (`kimi_linear`), not by the wrapper's release name, and its sparse attention indexer (32 heads of 128, LayerNorm-ed keys) is Kimi-K3's latent attention with one more block. Its safetensors headers (497,340 tensors) and Qwen3.8-2.4T-A95B's (1,609) are recorded by ranges, with no weight read, and held to the description: every tensor read is there at its shape, and the rest is listed.
- A Qwen3.5-layout directory is described in the form its index stores the experts in: Qwen3.8-2.4T-A95B holds each layer's 512 experts as two stacked tensors, where the layout's earlier releases are saved one tensor an expert.
- A request's penalties (repetition, presence, frequency), its logit bias, its allowed tokens, its grammar's mask (llguidance's, which the host still makes beside the step and uploads as a bitmask) and the end tokens held back until `min_tokens` are now put on its row of logits on the GPU, before the GPU makes the row's 64 largest logits, its sum of exponentials and its buckets. The host draws from those, as it did for a request that changed nothing, and reads 520 bytes a row in place of the row. Before, such a request read its whole row on the host at every step wherever the largest logits could not show the draw: always with a top-p and no top-k, a grammar with a top-p or no top-k, a penalty that pushed the 64th largest down, or a min-p with no top-k. The draws are the host's, token for token and seed for seed: the row the GPU makes is the host's bit for bit (each operation rounded alone, in the host's order), and log-probabilities stay those of the model's own row. A min-p with no top-k is now drawn from the largest logits too where they hold its cut.
- `glyd-engine topkcheck` checks the rows the GPU makes (masks of every density, the penalties, biases, end tokens put back) against the host's bit for bit, with their 64 largest, sums and buckets; `glyd-engine samplecheck CASE` serves a random model to requests of every kind of sampling at once (a JSON schema's grammar, penalties, a bias, an allowed list, plain) and holds each to its run alone and to the host's draws from the whole rows, and prints the host's time a step both ways. Part of #138.
- Several users decoding at once replay a CUDA graph of their padded rows on every family whose experts are on the GPU or in the expert cache planned on the GPU: Kimi-K3, GLM-5.3 (its latent attention with its indexers), DeepSeek-V4 and V4.1 (the compressed attention, its compressors, indexer and Engram) and Qwen3.8-Flash-Next (its picked attention, mean-pooled indexer and n-gram embedding, whose tables on the host give a step's rows as the host gathered them, their copy a node of the graph), as the dense, Gemma 4, Muse Spark and Qwen3.5 layouts already did. Each layer kind that reads or writes a sequence's cache or state takes a step's decode rows in one launch of each kernel, each row through its own block tables and states read from the step's metadata on the GPU; each row's sums are those of its own sequence's pass. With the expert cache planned on the GPU the graphs go up to 64 rows, one for each row count, unpadded (a padding row's choices would join the cache's plan): the plan on the GPU takes a decode step's call of up to 64 rows (another call of up to 8), and a call of more rows is planned on the host; a latent attention whose cache is in 12-bit pages keeps its steps of several rows eager. Part of #329.
- `glyd fit`, `run` and `serve` count the keys, values and states of a model on the dynamic route (the Qwen3.5 layout, Kimi-K3, GLM-5.3-Flash, GLM-5.3, DeepSeek-V4, Muse Spark, Qwen3.8-Flash-Next and the Nemotron-H layout at penguin). Before, these plans counted none ("0.0 GiB of cache") and the server's pools took whatever the GPU had left. They are now counted from the model's description, lowered as its loader lowers it, by the engine's own rule: each layer's rings and states, every user's states with a copy at its mark, the pool of state copies at block boundaries and each pool's first block. A model that needs more than one GPU holds one sequence across the GPUs, and its layers are cut with that sequence's share counted. Where no context is asked for and the model's row takes the most that fits, the context is halved until it fits.
- `glyd fit MODEL --users N` plans a server of N users on every path: the dynamic route, the lossy levels of the Qwen3.5 and Nemotron-H layouts (with the experts in the computer's memory too), and Gemma 4. A server of more than one user is planned without Gemma 4's draft model, because a drafted engine runs one sequence at a time. `serve --users N` loads that plan, so a Gemma 4 server of several users no longer loads the draft model.
- A served engine's pools take the bytes its plan gives them and no more. If the GPU has less free than that, the load is refused with the figures. The plan counts what the pools hold beyond their tokens: the states' copies and the first block of each pool. `run`, which answers one prompt at a time, plans one sequence as before.
- Ibis's server (`qwenserve`) sizes its expert cache's places and its parts' rooms with the planner's functions. Part of #239.
- A model's embedding tables can stay in the computer's memory: a description may hold its token embedding (where it is not the head) and its n-gram tables on the host, read in place from the checkpoint's files. Each pass's rows are gathered by the host and copied to the GPU with the pass. Qwen3.8-Flash-Next's description does this for its 95 GiB n-gram tables and its embedding, as Glyd 0.34.2 did, so none of them takes GPU memory. The rows are read without the system's read-ahead, so a long prompt does not fill the page cache with neighbouring rows. The planner counts these tables in the computer's memory, not the GPU's, and `fit` names them. Part of #140.
- The engine and its GPU library build with CUDA 13 again, as the GPU job (`nvidia/cuda:13.0.3-devel-ubuntu24.04`) and the bundles build them, with no warning from nvcc 13: the Hopper kernels' tensor maps are aligned as the toolkit that built the kernels aligns a `CUtensorMap` (CUDA 13's `cuda.h`: 128 bytes; CUDA 12's: 64), which `build.rs` takes from the version of the nvcc it runs, and every number the engine passes the driver is held to that toolkit's `cuda.h` when the kernels compile. A tensor map is made at an address the driver accepts (64-byte aligned; it was 8). `build.rs` stops where nvcc does not say its version, and compiles the kernels once (no second try with other flags).
- On Windows the engine reads a GPU's TCC mode from the driver's TCC attribute (35; it read 17, the kernels' time limit), so a GPU under WDDM is seen as one: its plans keep 1 GiB more free and `glyd doctor` says so. Part of #134 and #238.
- DeepSeek-V4.1 runs on the executor: the compressed attention's one lowering with V4.1's forms (CSA2's entries, indexer keys, picks and candidate blocks shared across layers, lagged mHC, Engram blocks), and the n-gram kind's kernels take both its forms (Engram's compressed vocabulary, its pad id through it, orders 2 to 4, no convolution; Qwen3.8-Flash-Next's unchanged). DeepSeek-V4.1 is a family of `glyd run`, `serve` and `fit` (penguin, one GPU). Its release quantizes otherwise than DeepSeek-V4 (FP8 in blocks of 32, its window FP8 whole, its entries FP4), so V4.1's activations are simulated at those, as V4's are at its own. The kinds' CPU reference rounds where the release's model.py does (each RMSNorm's output and the streams' collapse and update, once), takes an engine's picks of a compressed attention as of a latent one, and its case is held on its engine's own choices at the kind's bound; kindcheck takes lagged mHC. DeepSeek-V4.1-Flash's weight map is checked against its released safetensors index (the newest release's headers, read by ranges). Part of #333.
- `glyd run`, `serve`, `fit` and `glyd-engine pack` take the Qwen3.5 layout with experts (`Qwen3_5MoeForCausalLM`, `Qwen3_5MoeForConditionalGeneration`) at the kestrel, linnet and wren levels too. Before, these levels were refused: the lossy route packed and sized the tensor list of the dense layout only. The packer and the planner now read the model's description, so each expert's gate and up are saved as one pack and its down as another, beside the routers and the shared expert. A dense Qwen3.5 model's saved files and plans are the same as before, byte for byte. Part of #333.
- The expert cache, which keeps every expert in the computer's memory and only the busiest on the GPU, now takes the Qwen3.5 layout with experts and GLM-5.3 as released in FP8 (each FP8 expert packed on its own, as released). Their plans at penguin use it where the GPUs do not hold the experts; a plan cut over several GPUs begins a stage only at a GLM-5.3 layer whose indexer is its own. Part of #232.
- The vision tower is a kind of the description (`VisionDesc`, the Qwen-VL vision transformer: Qwen3.8-Flash-Next's) and an input stage of the executor that
  any family's description can use: the description builder reads a multimodal config's `vision_config` and image token and names the tower's tensors
  (a tower with deepstack layers, a text rotary whose M-RoPE sections do not interleave, or a key it does not know is refused in words); the executor
  opens the tower from the description, runs a prompt's images through it when a pass reaches their rows, writes its rows over the image tokens'
  embedding rows, and turns every row by its M-RoPE position (an image's tokens (p, p + row, p + column), the text after it from p + the larger side) in
  the attention and the mean-pooled indexer, as the release's engine did. Images come through the common server and scheduler (OpenAI image parts,
  Anthropic image blocks, `--image-pixels N`), and `glyd run --image PATH --prompt TEXT` reads them too. A prompt with images finds in the cache only
  what prompts with the same images left. The tower has a CPU reference at the release's rounding points. Before, the family's engine on the executor
  served text alone since the release's own engine was deleted. Part of #140.
- Internal: a model's config.json is parsed once into the typed `ModelConfig` and passed down. Each family's directory reader, the pack, hummingbird pack and usage tools, the ceiling tool, the tier checks, the plain dense kind's lowering and the planner's dense sizing take it where each parsed the file again; no plan, refusal or description changes.
- With the lossless 12-bit KV pages (`GLYD_KV=lossless`), a sequence copied back from the computer's memory is counted once in the pools' room. Before, its pages were counted twice from the moment its copy reached the GPU until the scheduler next looked at it. Where a pool of raw slabs ran short, the scheduler then paused sequences that had room and refused copies back, and a decode step of one sequence, which asked for its room a second time, stopped the engine with "the paged cache has no block left for token N". On an A10, Gemma 4's case whose layers share keys and values, with 8 users and every page raw, stopped so on 8 of 10 runs; the other 2 were cut off at 10 minutes, still pausing and swapping sequences. With this change it passed 15 of 15 runs. The pools are now read once every copy to and from the computer's memory has finished, so each page is counted once, and the scheduler's decode step uses the room its plan took. Part of #332.
- `glyd run`, `serve` and `fit` take the Qwen3.5 layout with experts (`Qwen3_5MoeForCausalLM`, `Qwen3_5MoeForConditionalGeneration`) as the Qwen3.5 family at the penguin level: every expert on the GPU, the layers split over several GPUs where one does not hold them. Before, these models were refused as an architecture the engine had no description of. Their lossy levels take them too (the lossy route packs and sizes by the model's description). Part of #333.
- Qwen3.8-Flash-Next is cut over several GPUs again, now through the executor's generic split (the one Qwen3.5, GLM-5.3-Flash, Kimi-K3 and Muse Spark take): each GPU a stage of the layers on a thread of its own, the rows handed over through host memory. `glyd run`, `serve` and `fit` cut it at penguin where one GPU does not hold it (`--split CUTS --devices GPUS` chooses), where before they refused a cut. Ibis's `qwenserve CKPT PACK --gpus 0,1` (`GLYD_GPUS=0,1 tools/serve.sh`) cuts the layers over those cards with each part's experts in a cache of its own, sized by its card (the cut by the planner's rule for an expert cache, or `--split K`), one request at a time as the release's engine did; a GPU named twice (`--gpus 0,0`, the split's check on one GPU) shares its memory between its parts. Before, a list of GPUs was refused: the release's own engine that split the family was gone.
- A model's draft head drafts across GPUs on the last stage (it holds the model's last streams, its LM head, and the embedding the head reads): a round's drafts there, its verify pass through every stage, every stage gone back to the drafts kept, the head again on the kept rows. Served through the scheduler, a split model that drafts decodes a round at a time. Before, a draft on a split model was refused.
- A stage after the first now has the rows' tokens, which an operation in it may read as the first stage's embedding hands them over: Qwen3.8-Flash-Next's n-gram embedding when its layer is on a later GPU (hash routing too). Before, such a stage read the tokens of whatever its buffer held.
- `splitcheck` runs a prompt past two chunks as well as the short one and takes the family's cases (`qwen4x`, `qwen4x-s2`, and `qwen4x-cb` with its pack in an expert cache a stage, `--mode copy|cpu`); `draftcheck qwen4x --split K` holds the drafted generation across stages to the model alone bit for bit and its rounds to one GPU's; `servecheck qwen4x-cb --gpus 0,0 --split 1` holds the served split's replies to one GPU's scheduler. Part of #140.
- `/v1/glyd/info`'s `precision.kv` now says the format the keys and values were loaded in: `12-bit` where the engine holds them in the lossless 12-bit pages (`GLYD_KV=lossless`, where the plan took them: the plan's `kv_format`), else `bf16`. Before, it said `bf16` for every model of the executor, 12-bit pages too. `memory.kv_bytes` of a model on 12-bit pages now counts the pages (with their escape and raw pools and the buffers a pass unpacks them into), which it left out, so `scratch_bytes` no longer counts them as working memory. `usercheck --kv12` holds the format the engine reports to the one the run asked for. Part of #332.
- GLM-5.3 (`glm_moe_dsa`) is a family of `glyd run`, `serve` and `fit`: penguin on the dynamic route, opened by the loader of the latent attention with plain residuals (FP8 as released), on one GPU or its layers cut over several, a stage's experts on its GPU or, where the GPUs do not hold them, in the expert cache as released. The planner begins a stage only at a layer whose indexer is its own: a layer that takes the picks of the one before it stays in that one's stage. Part of #333.
- The planner counts a latent attention's kv_b_proj and its indexer's products released in FP8 at the bf16 values the loader holds them as (two bytes a value), where it counted them at the FP8 share: by GLM-5.3's headers, 23.9 MB more on a layer with an indexer of its own and 14.7 MB on one lent its picks. Part of #333.
- GLM-5.3's MTP layer is a draft head on the description executor, on the draft-head operation Qwen3.8-Flash-Next's runs on: one lowering for every family's head (`lower::draft_head`: the head's blocks lowered by the model's own lowering, its input by the head's form), here DeepSeek-V3's joined form (enorm and hnorm, eh_proj of the two rows joined, a latent attention with an indexer of its own and the experts on a plain residual, shared_head.norm into the model's LM head). The description names layer 78's tensors, the CPU reference runs the head (a row run again at a position its caches hold takes its place, the latent attention's too), and the executor loads it as a draft part: FP8 as released, its experts held as the model's, its latents and indexer keys in rings after the model's, the model's LM head and embedding shared. A verify pass now takes the latent attention. `glyd-engine draftcheck glm-dsa` and `glm-dsa-f8` hold a drafted greedy generation to the model alone bit for bit and the head to the CPU reference on its own choices (its experts and its indexer's picks) at the kind's bound. Part of #333.
- Nemotron-H's mixture-of-experts layers are the Moe kind's block, made by the one expert loader from the layer kind and its roles' tensors, as Kimi-K3's and GLM-5.3-Flash's are; Nemotron-H's own blocks of experts are gone. What it needed are options any family can use: one block a layer; a latent with projections of the block's own; the block's other matrices at a layout of their own (six-bit at wren and hummingbird); relu squared experts' second matrices in the level's row layout, in the expert cache's places too, the host computing misses from their rows; a saved directory's packs read as saved; and a saved hummingbird directory's codebook rows, on the GPU, in the expert cache or on the disk. A call of the expert cache in several waves sums once, after its last wave. Part of #136.
- `qwenserve --gpus N` (Ibis's `GLYD_GPUS=N tools/serve.sh`) picks the card the executor loads Qwen3.8-Flash-Next on. Before, the executor that serves the family ignored the setting and ran on GPU 0. Part of #140.
- GLM-5.3 (`glm_moe_dsa`) as released in FP8 runs on the description executor: at the lossless level every matrix the release holds in FP8 with fp32 block scales (`weight_scale_inv`) is held as released, its E4M3 bytes bit for bit: the attention's and the dense MLP's matrices by the FP8 product, the experts and the shared expert by the experts' FP8 product (which now takes experts narrower than the model's width and an activation the packed products would fuse, as GLM-5.3's are: 4,096 rows over 6,144, SwiGLU with no limit), and kv_b_proj and the indexer's products as their E4M3 values with their scales, each value times its block's scale once in the latent attention's kernels. The CPU reference reads such a matrix as the release defines it (each value its E4M3 code times its block's scale). A small random model of the layout in FP8 is a logits case (`glm-dsa-f8`) held to the CPU reference of the layer kinds on the engine's own choices. Part of #333.
- The FP8 product of one matrix gives a row the same bits whatever shares its call: its grid is a block a row group of 128 rows that adds all of the row group's K in order (the experts' product's rule), from the matrix's shape alone, where it was as many blocks as the GPU held at once for the call's rows, which split a row group's K by the rows the call held. `foldcheck` holds a row's bits at every count of rows to its own at one row. Part of #333.
- Kimi-K3's two random cases and DeepSeek-V4's are held on their routers' and indexers' choices at the layer kind's bound (KL mean 1e-4, max 2.5e-4, best token 85%), no longer at bounds set from an engine's run. Kimi's cases run on their description's CPU reference, which the hand-written one computes term by term, on draws that are well conditioned (the depth mix's projections, the delta attention's values and decay). DeepSeek-V4's is held in three parts: the engine and the hand-written reference both without the release's simulated quantizations, on the engine's choices at that bound (the random draw's experts at the scale of the other matrices, so that the reference's own noise floor is within a tenth of it); each quantizing operation bit for bit on the reference's own input, a part of the case's check; and the whole model with the quantizations, its figures and each choice apart printed and never a pass or fail. The engine traces its compressed attention's indexer picks so that each pick apart is judged on the engine's own inputs. Part of #135.
- A plan never promises more tokens than the pool it sizes holds, with bf16 pages or the lossless 12-bit pages. The planner's 12-bit bytes per token are now the pool's: a sixteenth of the page plus its escape room and its share of the raw slabs, 1.3% to 2.2% more than before on the random case of every family the pages take (`kv12check` on an A10; it now requires the planner's figure to be at least the pages' own and at most 1% above it). The pool now gives each page exactly that escape room, set by the page's shape, instead of twice what the calibration counted. A page whose values need more room is made raw, and the newest sequence is paused where raw slabs run short. Plans now also count, once for all users, what the 12-bit pages' pools spend as the context grows: a raw slab for every page of one sequence, which lets a sequence alone always fit, and the bf16 rows the pages are unpacked into. This costs up to about half of one sequence's 12-bit pages at long contexts. Both formats are lossless, so a plan now takes the 12-bit pages that `GLYD_KV=lossless` asks for only where they reserve no more than bf16 pages for it, and never plans a lower level for them; the loader takes the plan's word, and `fit` and the plan's JSON (`kv_format`) say which format it is. One user mostly keeps bf16: gemma-4-12B at its whole context of 262,144 tokens takes 4,581 MiB in bf16 and would take 5,226 MiB in 12-bit pages, so on an L4 it is planned at penguin in bf16 (before, at penguin in 12-bit pages counted at 3,465 MiB, fewer bytes than their pools take). Several users share the cost: eight users of gemma-4-12B on an L4 are planned 19,680 tokens each in 12-bit pages against 10,144 in bf16 (23,824 before). Gemma 4's plans size a sliding layer's ring in whole blocks, as the pools give them out. When the pools' budget falls short of every user's context, they now hold one sequence's blocks in every group first, so one sequence holds the context its plan gives it. Part of #332.
- No two runs of one 12-bit KV write fill one page at once. A run whose page another run of the same write names now writes nothing, and the status counts it and names the page (words 14 and 15 of `glyd_gpu_kv_write`'s status). The engine then fails the pass with an error that names the block. A pass's rows past the blocks their sequence holds are not written, so block 0, which belongs to no sequence, is never written. Before, the long-context check grew a sequence once and wrote its later prompt chunks' sliding-window rows into block 0, several runs to a call. Those runs cleared and filled one page at once and gave its chunks and slabs back more than once. The pools' counts then went below zero (on an A10, a group's count of raw slabs taken 1 to 5 below and of escape chunks 6,137 to 6,240 below, read as 2^32 less those), so a later step found no slab spare and failed ("no block left"), on 10 of 31 runs of Gemma 4's long-context line in 12-bit pages (0 of 27 with this change). The check now grows a sequence before each pass, as the scheduler does, and gives up a sequence it has no room for, where the scheduler pauses the newest. `kvshapes` makes such a colliding write on purpose and checks that both runs are refused and that nothing of the pools is lost. `usercheck --ctx plan --kv12` plans with the 12-bit pages (`GLYD_KV=lossless`). Part of #332.
- The expert cache's host path adds a token's experts as copy mode does. Where the host computes some of a call's experts (the `cpu` and `auto` modes; DeepSeek-V4's and Kimi-K3's FP4 experts), each pair's weighted row now goes into the layer's own sum beside the GPU's, and a token's pairs are added in the order of its choices and rounded once, whoever computed them. Before, the GPU's share was summed and rounded to bf16, then the host's share was added and rounded a second time. The error was half a last place of the GPU's partial sum, which, where the pairs cancel, is many last places of the result. Kimi-K3's host pair now rounds where the GPU's does: the second product's fp32 sum times the weight. The activations the host computes beside the GPU (situ, DeepSeek-V4's SiLU) now use one exp and tanh on both sides, Cephes' (0.99 and 1.24 last places at most, against the CUDA library's documented 2), so a host pair is the GPU's to the bit. Checked on an A10 with random models: a reply beside others is now the reply alone to the bit in both modes, where before it differed by a KL of up to 0.29 (DeepSeek-V4) and 0.087 (Kimi-K3). Kimi-K3's cached block now traces its experts' choices for the batch checks. Part of #232.
- Gemma 4 is held to its CPU reference. The head kind has a rounding option, and Gemma 4's description says its release's: the logits a bf16 tensor from the head's product on, through each of the soft-cap's three operations, as transformers runs the released model and the engine already did. Both Gemma 4 random cases are drawn well conditioned (the q and k norms' weights small, the embedding drawn as every other matrix), and the plain case has a fixture from the CPU reference at the kind's bound; its earlier fixtures were the engine's own bits. Part of #135.
- `glyd-engine packcheck --engine` (development builds) checks each format the engine reads a saved directory in (glyd-v7 at penguin, kestrel, linnet and wren) against the engine's own run of the same random model packed as it loads, in the same layout and in the same run, bit for bit. It also checks the case's reference where one bounds the level. This works on every GPU generation with nothing recorded. Before, the formats were checked against bits recorded on one GPU generation, so on a GPU of another generation nothing was compared, and a level with no recording failed. The Hummingbird level, which no level packs as it loads, is checked against a digest recorded for each kernel set (`tests/packs/nemotron-h-hb.KEY.json.gz`, KEY as `sm89-l4-58sm`: the GPU's compute capability, the words of its name the kernel choices read and its SM count). A GPU with no digest now fails that line; before, it printed a skip and passed. `packcheck --engine --record` writes that digest and nothing else. Part of #231.
- `logitscheck` says on each line what held it: another implementation's numbers (`PASS`, a reference) or the engine's own recorded bits (`PIN`, which shows that nothing moved, not that the logits are right). It counts the two apart and names the cases held only by pins. A case with nothing compared on this GPU fails; before, it counted as within bounds. `kindcheck` may leave out at most one row in sixteen near an expert or indexer tie; before, it could leave out any number. A reference value that is not a number now fails the comparison. `kvshapes` fails a comparison where more than one value in a hundred needs the bf16 probability-rounding term of its bound. Part of #135.
- `usercheck --kv12` with small pools fails where no sequence was sent back for room. The GPU job's Kimi-K3 line now runs eight replies, which overflow the pools; the four it ran before never did. `roundcheck` adds a set of prompts totalling 56 rows that fits a pass of 64, and prints SKIP for a set that does not fit.
- `scripts/consumer_bench.sh` exits 1 where a Glyd row did not run, or where other engines were asked for and none of them ran a row.
- `glyd fit`, `run` and `serve` size a model by the fields of its family's row in the table of families (the layout its matrices take, whether its layers
  run across the GPUs, how its expert cache is sized, which matrices may wait in the computer's memory, whether it drafts with its own head), not by the
  family's name; a name the table has no row for is refused instead of being sized as another family. No plan of a family the engine runs changes.
  Part of #239.
- `glyd run`, `serve`, `preflight` and `supports` take the plain dense route from a model's config.json alone: every pre-norm dense decoder the description builder reads runs on it, under any name (the route was one architecture's, and a Hub name beginning `qwen3-` was taken for it where the config could not be read). What the dense kind does not run (biases in the attention, a scaled rope, an activation other than silu) is refused before anything is downloaded, with the setting named.
- `glyd prepare` makes any model the engine runs ready, at the level `glyd run` would load it at: it takes a run's own steps (the level and the support table, the plan, the pre-packed download or the pack into the cache) and stops before the load. It served one family.
- `glyd verify` takes a directory of the Qwen3.5 layout at a lossy level (kestrel, linnet, wren) as `glyd prepare` and a run pack it: the linear attention's products packed as one (the queries, keys and values with the gate z; b with a) are the save's own, where it refused the directory.
- A model of a kind the engine has no description of is refused with that (`X is a YForCausalLM model, which this engine has no description of yet`); no refusal says the engine "runs Qwen3 models so far" any more. The support table's row and a plan's `family` name the kind, `plain dense` (they said `Qwen3`). Part of #240.
- Muse Spark loads through the description executor's own loader. Its matrices and small tensors are read by the names its description gives them, and each layer's experts are made from the layer kind and their roles by the one expert loader (`dynamic::experts`), which now takes experts stacked in one tensor, experts that work in a latent, a router's logit scale and outputs normed before they are weighed, and holds them as a stage does: a hummingbird directory's codebook rows, the expert cache's places, or one GPU's slice of each expert's rows. The executor's loader in turn holds one GPU's slice of a matrix's rows where every layer is across a group of GPUs, and a stage's last layers' matrices in the computer's memory. Muse Spark's own loader and the tensor names it spelled are gone; the random model builds the same description as before. Part of #136.
- The description executor's loader reads what the Kimi delta attention's tensors need, as options any description can use: a matrix whose last member names no tensor has zero rows after its tensors (a fused product padded to rows the library packs and a group of GPUs slices); a small tensor can be several tensors one after another, as saved; the Kimi delta rule's `A_log` and `dt_bias` are read in fp32, its convolutions and gated norm in the type the operation says, and each is held to the length its operation reads; the matrix of a product that reads where another product left its input counts among a stage's matrices. Part of #136.
- Kimi-K3 loads through the description executor's own loader. Its description names every matrix and small tensor of its text model at its shape, the fused products padded as before; each layer's experts are made from their roles' tensors, MXFP4 as released with their scales, and the corpus pass behind the hummingbird level now counts the layers whose experts are all on the GPU. Kimi-K3's own loader of the attention, the dense MLP and the norms is gone. Part of #136.
- Kimi-K3's plan with its last layers' dense matrices in the computer's memory counts there what the load puts there: every matrix of such a layer's own products, its latent attention's and dense MLP's too, so the GPU memory the plan frees and the host memory it holds are the load's. Part of #136.
- GLM-5.3-Flash loads through the description executor's own loader. Its description names every matrix and small tensor of its text model (the delta attention's, the latent attention's and its indexer's, the dense MLP's, the four streams' mixes and the norms), and each layer's experts are the layer kind's block: at the lossless level its experts as released in FP8, with its shared expert where that is FP8 too, an option any family whose description names its matrices' block scales takes, in the expert cache's places as well; at a block level packed at it, in the cache's places of that level. The mHC streams' base and scale are read in fp32 by the loader. GLM's own loader of the weights and of the experts' layer is gone, and its hummingbird directory, which that loader refused, now loads. Part of #136.
- The FP8 experts' product adds each row group's K in one block, so a pair's sum no longer depends on how many tokens or experts share its call: GLM-5.3-Flash's FP8 experts in the expert cache's copy mode give the bits of the experts on the GPU at every prompt length (they differed from 128 tokens). Part of #136.
- Nemotron-H loads through the description executor's own loader. Its description names every matrix and small tensor of its layers (the Mamba-2 layers' products, convolution, A_log, D, dt_bias and gated norm, the attention's products, the norms, the embedding and the head), packed in the layout the level gives every matrix but the routed experts' (six-bit codes at wren and hummingbird); each mixture-of-experts layer's block is made as before. Nemotron-H's own loader of the weights is gone. Part of #136.
- A model of the dynamic route, on one GPU, its layers in stages or across GPUs, with or without the expert cache, is opened by the loader of the layer kinds its description holds, not by its family's name: one stage loader for every description, the experts' level from the options, a cache where one is given (refused in words by a loader whose experts the cache does not take). A description of other kinds is refused in words instead of being loaded as DeepSeek-V4. Part of #136.
- A model family's own config.json keys are read typed from the one parse of the file (`ModelConfig::own`, `own_top`), for Muse Spark, Kimi-K3, GLM-5.3-Flash and Nemotron-H so far: a key of another type than the reader's is refused with its name, and a needed key that is null is reported as missing. Part of #136.
- The quality bar reaches the hummingbird level (R14, part of #235): `glyd-engine ship MODEL hummingbird DIR --usage usage.json` codes the experts
  from a corpus pass's counts and then takes the pack through the same quality card and the same refusal to upload as kestrel, linnet and wren
  (before, `ship` refused the level, so a hummingbird pack had no card and no gate). `levelcheck` holds hummingbird's KL from penguin on random
  DeepSeek-V4, Muse Spark, Kimi-K3 and GLM-5.3-Flash models, each against twice its first measured run (mean KL 0.093, 0.021, 0.015 and 0.029 on an A10), beside the block levels of
  Qwen3.5, Gemma 4 and the state-space case; a level that does not load now fails the check, where it was skipped. Kimi-K3 and GLM-5.3-Flash were open at first
  (the corpus pass counted none of Kimi-K3's layers; GLM-5.3-Flash's hummingbird directory did not load) and are held now. docs/quality.md.
- DeepSeek-V4 is loaded from its config's layer kinds alone: one lowering of the compressed attention kind, its streams and its experts (the same operations as before, to the byte, on DeepSeek-V4-Flash-0731's config and the random V4) names every tensor the loader reads, so the family's own description of its layers is gone. The same lowering takes DeepSeek-V4.1's forms (ratios 1 and 2 without a window bias, compressors, indexer keys and picks shared across layers, candidate blocks, lagged streams, Engram blocks, the router's gate temperature). Part of #333.
- The Qwen3.5 layout's family is checked at the lossless level in the shape its larger checkpoints have, beside the small one's: a second random case, `qwen35-wide` (three value heads to a key head in the linear attention, six query heads to a key-value head, a head of its own, the text model under a model with a vision tower, an MTP layer in the checkpoint), in `kindcheck`, `logitscheck` (its fixture is the CPU reference's of the layer kinds), `usercheck`, `keepcheck`, `roundcheck`, `splitcheck` and the 12-bit pages' checks; the GPU job runs it. The family's first case, `qwen35`, is held to the CPU reference of the layer kinds as well (`logitscheck qwen35 --cpu-ref`). On an A10 the engine's logits on the wide case are within a KL of 1.6e-5 on average and 3.5e-5 at most of the CPU reference's, and 4 and 8 replies at once are the replies alone, token for token, in bf16 and in 12-bit pages. Part of #331.
- The plain dense kind's random case is named for the kind: `dense` (it was `qwen3`) in `logitscheck`, `usercheck`, `keepcheck`, `roundcheck`, `kv12check` and the pack checks, its fixtures `tests/logits/dense*.json.gz`. `kindcheck` runs it, its logits are held to the CPU reference of the layer kinds (`logitscheck dense --cpu-ref`), and the GPU job runs it through the scheduler and on the 12-bit pages again. Part of #139.
- The Qwen3.5 layout with experts runs on the description executor: a layer whose feed-forward is a mixture of experts (a softmax router, the chosen experts renormalised, a shared expert gated by a sigmoid) runs the experts' operation in the MLP's place. Its block is made from the layer kind and its tensors' roles by one loader (`dynamic::experts`), which any family whose description names its experts a tensor each can use: lossless where the level is, or at kestrel, linnet and wren. A small random model of the layout is a logits case (`qwen35moe`) held to the CPU reference of the layer kinds. Part of #333.
- The Kimi family's newer config (its sparse attention, `dsa_config`) runs on the description executor: on the latent attention layers it names, an indexer of a key a token picks the tokens the attention reads, its keys RMS-normed or LayerNorm-ed as the config says. The latent attention's indexer takes the keys' norm and pooled or per-token keys as options of the one operation. A second small random model of the family is a logits case (`kimi-dsa`) held to the CPU reference of the layer kinds. Part of #333.
- GLM-5.3-Flash's random case (`glm`) is held to the CPU reference of the layer kinds on the engine's own choices: its routers' experts and its indexers' picks. The case's choices are near ties that rounding alone takes the other way (rounding its residual to bf16 moves its logits by a KL of 5e-3 on the reference itself), so wherever the engine chose otherwise the reference's router or indexer is run on the engine's own input and must agree with it or be within a near tie, and the logits are held at the kind's bound with the engine's choices taken. Part of #333.
- Prompts that come in together give each the logits of its own pass on GLM-5.3-Flash: the streams' mixing weights are summed by one kernel chosen by the layer's width and rounding, never by the rows the call holds (a prompt of 7 alone and beside two others had summed them in two orders). `kindcheck` holds a latent attention's indexer to the rule the logits checks hold it to: the reference takes the engine's picks, and each pick apart is judged by the reference's indexer on the engine's own input. GLM's head rounds the logits to bf16 as its releases' do. Part of #333.
- GLM-5.3 (the full-size family, `glm_moe_dsa`): its released config describes its released checkpoint (the indexers' schedule as transformers reads it, the indexer's FP8 products), and its layout runs on the description executor by its layer kinds: the latent attention's rotary (interleaved pairs of the shared key part, the query heads and the indexer's first channels), a layer whose indexer is shared attending to the picks of the layer before it, the plain residual with the release's rounded norms. A small random model of the layout is a logits case (`glm-dsa`) held to the CPU reference of the layer kinds on the engine's own choices. Part of #333.
- Gemma 4: a config with `num_kv_shared_layers` (the E2B and E4B releases) and `use_double_wide_mlp` describes. The last shared layers' attentions read the keys and values of the last earlier layer of their type (the attention kind's `kv_from`) and hold no cache of their own; their MLPs are twice as wide. The executor runs such a layer as the one attention operation reading the store layer's cache.
- Gemma 4's per-layer inputs (`hidden_size_per_layer_input`, E2B and E4B) describe and run on the CPU reference: a second table and a projection of the embedding make each token's inputs once, and each layer adds a gated branch of its own input after its MLP (the layer scalar after it). The executor does not run them yet, so neither release loads.
- A Gemma 4 directory whose generation_config.json is present but not valid JSON is refused with the file named; before, its end tokens (the tool response's among them) were dropped silently and generation did not stop there.
- Qwen3.8-Flash-Next (Ibis's model) loads on the description executor with its routed experts from a pack of codebook rows (`glyd-hbr-codes/2`: cb2, cb3,
  cb4 or ternary per expert) in the shared expert store: a layer's places on the GPU sized by the room left after the always-on matrices and each user's
  states, the pack's file mapped as their host tier, misses computed by the host. Before, the executor refused the released model (its experts do not fit a
  16 GB GPU). The fast, precise and best packs take the same sidecar and skipping on both loaders (one rule). The executor takes the experts at any
  level, lossless at penguin. Part of #140.
- `paritycheck` and `logitscheck` hold the family's executor to the CPU reference of the layer kinds, not to Ibis's own engine: the two run different
  kernels of the delta rule, so their bits part there. The family's two random cases are held at the bound the Qwen3.5 layout's fixtures hold (KL mean
  1e-4, max 2.5e-4); the 5e-4 the first case's fixture carried was fitted to a run of the executor and is withdrawn. A router's choice taken the other
  way is no longer covered by a wider bound: wherever the executor's choice is not the reference's own, the reference's router run on the executor's
  own input must make the same choice or one a near tie from it, and the logits are held to the reference run again on the executor's choices; the
  figures against the reference's own choices are printed beside them. At penguin the checks also read the experts back from the GPU and hold them
  to the checkpoint's bits, and the second random case's experts are no longer on the six-bit grid, so a lossy load under the lossless level's name
  fails. Part of #140.
- Where the engine computes experts on the host (an expert cache whose mode gives the host its misses: cpu, split or auto, and the codebook cache),
  `usercheck` with prompts one a pass, `keepcheck` and `roundcheck` hold each row run beside others to the same row alone at the kind's lossless bound (KL
  mean 1e-4, max 2.5e-4; the best token the same wherever the lead clears 0.1), not bit for bit, and say why: the host and the GPU sum a pair in different
  orders, and which share of a call the host takes turns on what shares the call and on the places' state. Each row is judged by the first discrete
  choice the two runs made apart in its sequence's history (an expert route or an indexer's pick of pools, every layer and step, in causal order): none
  apart, the row is held to the bound; a near tie (below 1e-2 on each run's own input), the row and every later one are reported, not failed, with that
  choice; anything wider fails. The lines count rows held, reported and failed apart. Everywhere else (every expert on the GPU, copy mode) they stay
  bit for bit. Before, those checks failed on the codebook cache's bits alone. Part of #140.
- `fit --machine NAME` no longer turns on the computer that plans it: a preset says whether it has NVIDIA's cuBLAS (none of them: the engine never ships
  it), and a machine described in JSON says so with `cublas`. DGX Spark's plans had a long prompt's chunk of 4,096 tokens when planned on a computer with
  cuBLAS and 2,048 elsewhere. Part of #140.
- Qwen3.8-Flash-Next's MTP layer is a draft head on the description executor: its config's `mtp.*` are described (`MtpInput::Streams`: the model's last
  streams normed as one vector and each stream projected by `fc_hidden`, the next token's embedding normed and projected by `fc_embedding` added to each,
  an indexed attention and its experts in gated residuals as the model's layers, its own final mixer into the model's LM head), the CPU reference runs
  it, and the executor loads it as a draft part (its experts held as the model's, its keys and values in rings after the model's, the model's LM head
  and embedding shared). A drafting round checks the drafts in one verify pass whose rows are the steps', then goes back to the rows kept: the delta
  rule's and its convolution's states and now the n-gram embedding's last tokens and convolution. `glyd-engine draftcheck qwen4x` holds a drafted
  greedy generation to the model's alone bit for bit and the head to the CPU reference at the family's bound. Part of #140.
- `qwenserve CKPT PACK --port P` serves Qwen3.8-Flash-Next on the description executor through the common scheduler (the server every model of the executor
  has), its routed experts from the pack in the expert cache (`--places N` a layer, else the plan's); Ibis's own request loop (`Qx`) is gone.
  Not on the executor: drafting over the expert cache (a verify pass takes experts held whole on the GPU). `glyd-engine
  servecheck qwen4x-cb` holds a served greedy completion to the same tokens through the scheduler in one process. Part of #140.
- `glyd run`, `glyd serve` and `fit` take Qwen3.8-Flash-Next at penguin through the dynamic route's openers, the same as every family of the executor: the
  release's weights exactly, every expert on the GPUs (one GPU, or its layers cut over several where one does not hold them), sized from the files' headers. The released model needs about
  327 GiB on one GPU, so every machine preset of one GPU refuses it in those words; a model of the family that fits one GPU runs. Its packs of codebook experts (precise,
  best, fast) are served by `qwenserve CKPT PACK --port` and, at the hummingbird level, by `glyd run` too. Before, `glyd run` and `fit` refused the family whatever its size. Part of #140.
- Qwen3.8-Flash-Next's own engine is gone (`model_qwen4x.rs`, its development checks `qxlayers`, `qxcb`, `qxbench`, `qxprod`, `qxhost`, `qxtoy`, and the
  standard-input server): the description executor runs the family everywhere. What it kept of that engine moved: the family's kernels the executor launches
  (`kern::qwen4x`), its experts held whole on the GPU (`moe_qwen4x::QxMoe`, since replaced by the Moe kind's block). `paritycheck` holds the executor to the CPU reference alone, layer by layer
  (the old engine's record stays in `tests/fixtures/qwen4x_ibis_rows.json.gz`). `qwenserve CKPT PACK` without `--port` now says to serve over HTTP:
  the JSON-lines protocol on the standard input was that engine's, and only development scripts used it. `qwenget` downloads as before. Part of #140.
- The description executor decides whether an engine holds several sequences, runs a verify pass, and which state types it reports from the operations of
  the model's description, not from the family's name. Qwen3.8-Flash-Next on the executor serves several users at once, its sequences batched in one pass.
- The planner prices a step of many users through the expert cache by the distinct experts the step misses, each read once, where it had priced one user's misses at any number of users.
- At many users a step's experts are placed busiest last, so that they stay on the GPU for the next step.
- `glyd-engine ceiling --stats` follows the expert cache's queues layer by layer (the copies of a layer wait behind the previous layer's promotions, which wait for its products; a step copied whole has the CPU wait for it). On the RTX 4080 SUPER's measured runs of random DeepSeek-V4 and Kimi-K3 at the release's widths, calibrated on each model's copy run, it predicts the auto runs at 1 and 8 users within 7% (DeepSeek-V4 at 8 users: -6.8%, where it was -13.4%). `storebench --out` writes each layer's totals, with the calls copied whole.
- Development builds can plan the expert cache's decode steps on the GPU (`--device-plan`; `tiercheck` and `storebench --device-plan`): for DeepSeek-V4's and Kimi-K3's FP4 experts, decode calls of up to 64 users split their misses between copies and a CPU thread as the CPU's plan does, with no CPU wait inside a step, so a decode step is one CUDA graph (checked on an A10 with random models). Part of #327.
- DeepSeek-V4 is paged like every other attention model on the executor: its sliding window and its compressed entries (the attention's and the indexer's) live in the executor's block pools, a compressed group's block holding 16 entries (16 x ratio tokens). A sequence takes the blocks its tokens fill instead of a whole context's entries, so the page budget, preemption, swapping to host memory and prefix sharing apply to it. A start is found by name in whole blocks of every group: for DeepSeek-V4's ratio-128 layers, in steps of 2,048 tokens.
- A sequence's swap to host memory does not hold up the next step: its copy runs beside the steps after it, and a step waits only for the part of the copy that reads blocks it takes (the first few blocks of each group are copied first).
- A sequence on 12-bit lossless KV pages is swapped in its 12 bits: each page moves as it is, with its escape chunks and raw slab, and is lent new ones where it is loaded (GPU library C API 21: `glyd_gpu_kv_image_bytes`, `glyd_gpu_kv_save`, `glyd_gpu_kv_load`).
- Deterministic capacity on 12-bit lossless KV pages: a request is never refused because its keys and values compress worse than the calibration. Where the raw pool is short of a slab for every page the next pass writes, the newest request is paused (swapped or recomputed) and its pages' chunks and slabs go back to the pools; a request alone always fits. Part of #141 and #328.
- Part of #138. With `GLYD_ENGINE_OVERLAP=1` (off by default until it is joined with the batched decode, the row-bucket graphs and the pieces), a served model's step is launched before the step before it has been read, where every sequence in that step takes its largest logit (greedy, no log-probabilities): the next step's rows read their tokens on the GPU, and the host sends the tokens, ends the sequences that ended and schedules while the GPU runs. A decode step no longer waits on the whole GPU stream: its inputs and samples are copied through pinned memory and the wait is for the step alone, a block table that changes is copied on the stream, and a step whose requests draw (not greedy) has its 64 candidates a row made and copied with it. On every model on one GPU, an expert cache too where its layers are planned on the GPU (`--device`; its end of a step runs on a step that lands with none queued after it, one in 16 or fewer): a recurrent model's states (Qwen3.5, Kimi-K3, GLM-5.3-Flash, DeepSeek-V4) are copied at a prompt's end and at block boundaries as the next step is launched, the 12-bit pages' status is copied with the samples, and Qwen3.8-Flash-Next's n-gram embedding reads the token ids made on the GPU.
- `GLYD_PROF=1` and `GLYD_ENGINE_STEP_PROF=1` give each step's GPU time and the GPU's idle time before it (median and mean), from events at the step's first and last work.
- Models split over GPUs (`--split`, `--tp`) and models with a draft model are served by the scheduler too, one request at a time: a drafted model's decode step is a drafting round, and a request that asks for log-probabilities or `min_tokens` is no longer refused on these models (it runs plain steps).
- A draw no longer reads the whole row of logits on the host where the GPU can make what it looks at: a top-p with no top-k takes the row's sum of exponentials, log-probabilities the row's log-sum-exp and its own 64 largest logits (under a grammar too, from before the mask), a grammar's mask is put on the row before its top-k, an allowed-token list takes those tokens' logits, and a draw over the whole vocabulary (temperature alone, or a top-k past 64) takes the row's weights in 1,024 buckets and the tokens of the bucket it lands in. The same tokens as the whole row gives.
- DeepSeek-V4 with its experts in the expert cache and the decode calls planned on the GPU (`--device-plan`) plans them there in copy mode too, so its decode step is one graph and its steps can be launched ahead. The expert cache's cold state (`ExpertStore::cold`) now resets the GPU plan's own state (which experts the host computed lately, its step and clock) and gives the plan the times it resets, so two runs from it plan alike; with an expert cache no capture of pieces is tried (a prompt's chunk plans its calls on the host).
- Consumer benchmarks for every release (P20): `scripts/consumer_bench.sh` measures the models of a GPU's memory tier (8, 12, 16, 24 or 32 GB,
  `benchmarks/consumer/matrix.tsv`) on Glyd, llama.cpp, Ollama and LM Studio on the same GPU with `glyd bench`: the same weights at about the same
  bits (llama.cpp's GGUF made from the same checkpoint, the same file for Ollama and LM Studio), no draft model on either side, each run's command
  lines, versions and server log kept beside its result. `glyd bench --report DIR` writes the comparison page: per GPU each engine's largest model at
  20 tokens/s or more, and each model's runs side by side. Results record `--engine`, `--source`, `--bits` and `--params`. The `Consumer bench`
  workflow runs it on a self-hosted GPU runner when a release is published. `glyd bench --suite occupancy` (1, 8, 32 and 64 at once) is the 1x H100
  occupancy check; the H100, H200 and the tiers' consumer cards are in the bench's spec-sheet bandwidths. Part of #242.
- GLM-5.3-Flash runs on the description executor alone: its development engine is removed (`model_glm.rs`, `mla_glm.rs`, `mtp_glm.rs`, `kcheck_glm.rs`, `glm_serve.rs`, `glm_cb.rs`, `draft_loop.rs` and the codes block of `moe_glm_cb.rs`: 5,032 lines), with its development commands (`glmserve`, `glmcbtest`, `glmcbblock`, `glmkernels`, `glmlayers`, `glmdyn`, `glmtoy`, `glmmtp`, `glmmtpreal`, `glmspec`, `glmreal`, `glmprof`, `glmdequant`, `glmdecode`). What the executor loads GLM by is `kern/glm.rs` and `kern_glm.rs` (the kernel tables); `glmrandom` stays. GLM's experts are tiered by hummingbird and the block levels (R12). Its MTP drafting went with the engine: R6 (#145) puts the MTP head kind on the executor.
- Ibis keeps the codes pack reader (`cb_pack.rs`). Part of #234.
- The engine runs the GPU library's operations with its own kernels (the packed layouts' unpacking, the experts' plan, the step products of 1 to 64 tokens and the prompts' products, the grouped experts' products, the 12-bit KV pages' write, unpack, gather and attention, the lossless FP8 format and its products), compiled from the GPU library's own source into the engine (`gpu/glyd_gpu_kernels.h`, `glyd-engine/kernels/fold.cu`), not by calling the GPU library. It decides itself which kernel, or the matrix decoded for cuBLAS, takes a packed product of a prompt's length on a GPU, reads the GPU's class from its name, and sizes the 12-bit KV cache's pages, pools and decode workspace. `glyd-engine foldcheck` (a development build; in the GPU job) compares every output and every such answer with the library's, for every GPU class the library knows; a development build's `GLYD_ENGINE_FOLD=lib` runs the library's instead. An NVIDIA build of the engine loads no GPU library: its own kernels take every call, and one they do not take is refused as the library refuses it. `GLYD_GPU_LIB=PATH` still loads the library (`foldcheck` compares with it); an AMD build loads its library as before.
- The GPU driver (NVIDIA's, and HIP's runtime in an AMD build), Glyd's GPU library and cuBLAS are each reached through one interface (`src/device.rs`, `src/gpu_ops.rs`), with nothing changed on the GPU: every check gives the same verdicts and the logits fixtures the same bits, and on an A100 (2026-11-24, `benchmarks/gpu/a100-device-seam-2026-11-24`) `bench --compare` puts every pair of runs before and after it within the noise band.
- `glyd-engine/docs/design/kernel-libraries.md`: which operations use NVIDIA's libraries and which Glyd's own kernels, per GPU, with the numbers measured so far and the test that decides each open row; on the same A100 cuBLAS multiplies a decoded matrix 2-10% faster than Glyd's own dense product, and keeps it.
- The decode attention's workspace puts its partial outputs on a 16-byte line: a batch whose sequences, heads and splits multiplied to an odd number faulted with a misaligned address (C API 23). Part of #134, #238 and #255.
- `serve` plans a Qwen3.5-family or Nemotron-H model for its `--users`: each user's states and context, as the executor gives them. Before, the plan counted one user, and on an A100 SXM4 40GB Qwen3.5-0.8B served to 8 users used 5,054 MiB against a plan of 3,037.
- `glyd-engine plancheck` now reads the GPU memory the server used. On the A100 it printed "memory -" in every case, so its memory gate failed them all.
- Decode for several users at once is predicted as one step for all of them. The step reads the weights once, plus each user's keys and values, plus a per-layer time for each row past the first, fitted from each GPU class's records. Before, the A100's 8-user predictions for Qwen3.5-0.8B and gemma-4-12B were 78-193% too fast. Each class also fits its own figure for the lossless layout: the A100's 12-bit runs had been predicted 28-39% too slow.
- `plancheck` takes `--ctx N`. It also predicts what bench measures when several users send their prompts at once: each reply waits for the prompts read after its own, and the first token comes after half of the prompts.
- A plan where users share pools of blocks (Qwen3, Qwen3.5, Gemma 4, Nemotron-H when served) now holds at most what the GPU has left for their cache. On a 23 GB A10, a dense model served to 8 users at 16,384 tokens had been planned at 31,867 MiB; the server took 21,889. 3 of the 2,250 recorded plans change, all three over their GPU before.
- Penguin's decode is now predicted from the layout the loader takes, the 12-bit one everywhere but Ada, read at a share of its own. Before, it was the tiered layout at the RTX A6000's share, and the 12-bit runs measured on the A10 were predicted 19-25% too slow.
- Prompt speed is now predicted against the GPU's measured memory rate instead of its listed tensor rate. A GPU class with no records takes its prompt figures from every other class.
- The shipped records hold recent releases only: Qwen3.5-0.8B and gemma-4-12B on the RTX 4080 SUPER, the A100 and the A10 (27 records). With them, each class's runs predicted from the other classes' figures were off by a mean of 23.5% (A100), 17.7% (A10) and 24.7% (RTX 4080 SUPER) for prompts; before, the A10 was 119.7%. Decode was off by a mean of 51.9%, 17.0% and 14.4%. From a class's own records less the one predicted, decode was off by 5.9%, 3.5% and 0.9%.
- `fit --json` shows each stage's share of what the computer's memory holds for a model in stages (`spread.host_per_stage`; the shares add up to `host_bytes`). The dynamic route's loaders now load from the plan alone: its stages or slices, each stage's expert places, and the memory the plan gives them. Part of #150 and #239.
- The Qwen3.5 layout (Qwen3.5, 3.6 and 3.8 dense) runs at penguin, lossless: `glyd run Qwen/Qwen3.8-27B` loads it on the dynamic route, on one GPU where it fits (served to several users at once through the scheduler) or with its layers cut over the machine's GPUs (two A100 40 GB or two RTX 3090 cards; one user at a time there). Its lossy levels run on one GPU or, where one does not hold the model, in stages over several. `fit` plans it from the files' headers: Qwen3.8-27B at about 36.1 GiB by the planner's estimate, 39.1 GiB on an A100 or H100, where it is held in the 12-bit layout.
- The dynamic route reads `--ctx` as `--context`, as the one-GPU paths do. Part of #331.
- A quality bar for the lossy levels (R14): `glyd-engine quality` measures any OpenAI-compatible server on one fixed suite: next-token KL after 192
  prefixes of four fixed texts, and small reasoning, code and long-context task sets (40, 40 and 4 a length) made from a seed, with known answers and
  no dataset. `quality --card` takes a pack's card against the lossless level of the same model and holds it to the level's bar (kestrel: mean KL
  0.02, top-1 94%, a task 5 points; linnet 0.05, 91%, 7.5; wren 0.08, 86%, 10; hummingbird 0.12, 90%, 10): publish or refuse. `ship` writes the card
  into the pack (`quality.json`, and a Quality section of its README) and does not upload a lossy pack without a passing one. `glyd fit` shows each
  level's figures, or "not measured". `quality --table` sets cards side by side by bits, for comparisons with GGUF, AWQ and FP8 at equal bits
  (llama.cpp's log-probabilities are read as well). docs/quality.md. Part of #235.
- Kimi-K3's and GLM-5.3-Flash's latent caches can be held in the lossless 12-bit KV pages (`GLYD_KV=lossless`, as for the dense families): a latent is one stream of the page format, Kimi-K3's 576 values a token in five heads of 128 and GLM-5.3's 512 in four, and the latent attention reads a sequence's pages unpacked to bf16, so its outputs are the bf16 cache's bit for bit. GLM-5.3's indexer keys stay bf16. A latent's decode reads more bytes than with the bf16 cache until the attention reads the 12-bit pages in place.
- The GPU library's `glyd_gpu_kv_unpack` skips a negative page number (C API 21).
- The tokens a GiB of the 12-bit pages are held to the planner's for every format: by the pools' layout (a unit test, at 2 GiB: heads of 128 +4.0% against the planner's 1.59 bytes a value, heads of 256 -1.6%, a K=V head of 512 -1.4%, Kimi-K3's latent -2.3%, GLM-5.3's -2.7% against a sixteenth of a page), and on the GPU by `kvshapes`, which fills a pool of each format and holds it to the same 5%. Part of #332.
- A prompt's products of the lossless (tiered) and lossy layouts are decoded once to bf16 and multiplied dense (cuBLAS, or the engine's own product) from 512 rows on a GPU whose route table measured no crossover for that layout: an A100's, where the library's fused prompt kernel took them at any length (the 12-bit layout there is decoded from 769 rows, as measured). The GPUs and layouts the table has a crossover for keep it. The families whose descriptions take the decoded way have it (the Llama-style dense ones, Qwen3.5, Nemotron-H); the decoded matrix's room and cuBLAS's handle are now made only where a matrix takes that way at a chunk's rows.
- A prompt chunk's attention for heads of 64 and 128 (the Llama-style dense models, Nemotron-H, Muse Spark) runs a FlashAttention-2 loop of the attention kind's own: tiles of 64 keys copied by cp.async (the values while the scores are made, the next keys while the values are summed), only the tiles at a row's diagonal or window edge masked, and a key-value head's query heads in one block, so each tile is read once for all of them. Over the 12-bit KV pages the chunk's pages are unpacked to bf16 first and the same kernel runs, so the outputs are the bf16 cache's bits. A row's output is now the same bits whatever chunk or start it is in (`attncheck` runs the rows in two calls). Heads of 256 and 512 keep the GPU library's kernel.
- `GLYD_PROF=1` shows a matrix's decode to bf16 and the 12-bit pages' unpack for a prompt as stages of their own. A development build's `GLYD_ENGINE_DECODE_FROM=N` takes the decoded way from N rows whatever the route table says (a large N: never). Part of #255.
- Several users decoding at once on the description executor: a step's rows that decode take each attention layer in one launch of the preparation and one call of the decode kernel, each row through its own sequence's block table, where there was one of each a sequence a layer, and the gated delta rule's and Mamba-2's convolution and recurrence take a step's rows in one launch, each row through its own state. A step of nothing but such rows replays a CUDA graph of its rows padded to 2, 4, 8, ... up to the users served (every size captured before the first request), as one user's step already did, for models made of attention layers, such recurrent layers and operations on each row alone (the Llama-style dense models, Gemma 4, Muse Spark, the Qwen3.5 layout, Nemotron-H). Each row's tokens are those of its own pass, bit for bit, over bf16 and 12-bit KV pages alike. On an A100 (40 GB) with bf16 pages, the attention's part took 8 users' decode tokens/s per user from 48.5 to 83.8 on gemma-4-12B at wren (with its graph) and from 190.4 to 236.1 on Qwen3.5-0.8B at kestrel, one user unchanged; on an A10, the recurrent layers' part and their graph took Qwen3.5-0.8B's from 230.7 to 292.4 with short prompts and from 165.5 to 194.5 with 1k prompts.
- Full prompt and mixed steps (a chunk's rows: long prompts, alone or beside decode rows) run in pieces: the products, norms and experts between two attention or recurrent layers are one graph each, captured when the server starts, and the attention runs eager between them, so the host queues one launch a piece where it queued every kernel. A replay is the eager pass bit for bit (pieces are captured for a pass's exact rows, not padded); decode steps of models whose steps take no whole graph (a latent attention whose cache is in 12-bit pages) run in pieces too, at 2 to 16, 32 and 64 rows, captured at start; passes of other sizes, and passes whose products take cuBLAS (the A10's and A100's prompt passes, where pieces cost 0.7% of a full pass's GPU time on gemma-4-12B), run eager. A step's metadata (positions, the decode rows' slots and their states' addresses) is written to the GPU in one copy, which every graph reads.
- `GLYD_PROF=1` prints the attention's decode calls and the piece graphs replayed a pass; a development build's `GLYD_ENGINE_ROWS_GRAPH=0` and `GLYD_ENGINE_PIECES=0` run such steps and passes eager. Part of #329.
- A development build set `GLYD_PROF=1` times the description executor's passes by operation on the GPU itself, with no external profiler: CUDA events after each operation (inside the decode step's graph where a step replays one), the GPU time a pass of each kind (decode rows, prompt chunks, both) by operation, and each scheduler step's wall time split into its passes' GPU time and the rest, with the time between steps. `glyd-engine bench` prints them under each load and keeps them in the result (`gpu_profile`); `serve` answers `GET /v1/glyd/prof`; `glyd-engine run` prints them at its end (docs/bench.md).
- A served executor model's sampled replies whose draw looks at no more than the 64 largest logits (a temperature with a top-k of 64 or less: Gemma 4's defaults) draw from those, made on the GPU after the step, in place of copying each row's logits to the host (262,144 of Gemma 4's) and drawing there; any other draw reads the row as before. `usercheck` holds them to the rows' logits. Part of #138.
- `serve` with `--users 1` of a model with sliding-window layers (Gemma 4) answers prompts longer than the window and a chunk (from 1,552 tokens for Gemma 4, whose window is 1,024 and chunk 512). Before, such a request never got a reply: the room taken for the whole prompt held the sliding layers' blocks of the prompt's last window, the one user's pool had none left for the first pass, and the request was sent back and let in again without end (seen on an A100 with 4,000 and 8,000-token prompts: no reply after 82 minutes). The room now holds what the first pass reads. A request that the cache cannot hold even alone now ends with an error rather than waiting.
- The same rule gave back, at any number of users, the window before a kept conversation's end (or a start found in the cache) when the prompt added more than a chunk to it: its first pass read the sliding layers' window from blocks taken again, not the conversation's keys and values. It keeps them now.
- `bench` ends the server it started however the bench ends: Ctrl-C, SIGTERM (`timeout`) and SIGHUP kill it first, and on Linux the server is killed when the bench is, a SIGKILL included. Benches ended by `timeout` used to leave their servers running.
- One latent attention operation for every latent-attention model on the description executor (Kimi-K3, GLM-5.3-Flash): its heads, latent widths, shared key part, where its input products are, its output gate and its indexer come from the model's layer kinds, and one set of kernels runs it (kernels/mla.cu). Kimi-K3's and GLM-5.3-Flash's own latent attention blocks on that route are gone.
- Kimi-K3's and GLM-5.3-Flash's latent caches (and GLM-5.3's indexer keys) are now pages of the executor's pools, as every dense attention's keys and values are: the scheduler serves these models with the same page budget, swaps a sequence sent back for room to the computer's memory and copies it back, keeps their delta-attention states at a prompt's end, and shares a prompt's start between requests. Before, each sequence held a cache of the whole context, never shared or swapped.
- DeepSeek-V4's window cache takes half the GPU memory it did (its keys are its values: one buffer where two were made). Its indexer's pick is the same operation and kernel as GLM-5.3's.
- The kernels are the same ones in the same order (on the host emulator every moved kernel gives the old one's output bit for bit), and the GPU job's logits, user and tier checks run these models. Part of #135 and #141.
- Qwen3 dense runs on the description executor, the one that runs Gemma 4, Qwen3.5 and the other families (R3c): its layers are lowered from config.json to the shared operations (the attention kind, the gated SiLU MLP, the RMS norms), and the same lowering takes every Llama-style config the description builder reads (Llama, Mistral; Llama 3's scaled rope and Qwen2's attention biases are refused, named). The hand-written Qwen3 engine and what only it used (its KV cache tables, `kvtest`, `stress`, `recompute`, `rowcheck`, `batchcheck`, `kvcal`, `calcheck`, `score`, `info`) are removed.
- `glyd run` and `glyd serve` take Qwen3 at the kestrel, linnet and wren levels as well as penguin. A server takes up to 64 users at once (it took 8), each user's keys and values in pages; the 12-bit lossless pages are there with GLYD_KV=lossless, as for Gemma 4. Without it the keys and values are bf16 (lossless, 2 bytes a value where the old engine's cache took about 1.6), so `fit` plans less context for Qwen3 on the same GPU.
- A Qwen3 model packed by an earlier glyd for its own engine (glyd-v4 or glyd-v3 with `engine.safetensors`) is packed again in the cache on the first run (a glyd-v7 directory); a directory you packed yourself is refused with the words to pack it again. `glyd run Qwen/...` in a terminal chats without serving the page at a URL, as the other families do. Part of #139.
- Qwen3.8-Flash-Next (Ibis's model, `qwen4_exp`) is described from its `config.json` like the other recent families: its gated residuals over four streams and their final mixer, the Qwen Sparse Attention indexer on its GQA layers, and its hashed n-gram embedding are layer kinds with parameters, with a CPU reference each. The description names every tensor the released checkpoint's language model has (the vision tower and the MTP layer left), and Ibis's own reading of the config is the same model, number for number. On Ibis's random test model the reference of the description gives the logits Ibis's engine recorded on an RTX 4080 SUPER to a KL of 8.5e-6 on average (5.0e-5 at most) over 13 positions, the same best token at every position with a clear lead. The description lowers to the shared executor's operations (the streams operations take the gated residuals as a parameter, the gated norm a sigmoid gate, the indexer's pick unweighted mean-pooled keys, and a new n-gram embedding operation) for models whose experts and n-gram table fit the GPU, held to a CPU-reference logits fixture (`tests/logits/qwen4x.json.gz`). `glyd run` takes the released model on the executor too (at penguin, and its codes packs at the hummingbird level). Part of #140.
- DeepSeek-V4, GLM-5.3-Flash, Kimi-K3 and Muse Spark run the description executor's operations of their layer kinds for the residual streams (mHC), the depth mix, the gated residual, the RMS norms, the gated MLP activation and the mixture of experts: one operation a kind, the families differing only in the kinds' parameters, each keeping its own rounding points. Part of #135.
- `fit` predicts decode from the rate this computer's GPU reads its memory at, measured on the GPU's first use (256 MiB read 5 times, the link and the computer's memory likewise; kept in the cache) in place of a table of bandwidths, and shows the prompts' speed and a p10-p90 band. On an RTX 4080 SUPER (2026-11-23) the predictions were within 3% of what `glyd-engine bench` measured, in-sample (the constants were fitted on these same runs): gemma-4-12B 84.8 tokens/s predicted at wren against 86.2 measured and 62.3 at kestrel against 63.3, Qwen3.5-0.8B 568.7 at kestrel against 561.9 and 675.0 at wren against 657.9, prompts of about 1,000 tokens 3,571 tokens/s against 3,570 (gemma-4-12B) and 26,718 against 27,073 (Qwen3.5-0.8B). Every reply that runs alone is recorded with the plan that loaded it, and the runs on a GPU then set its predictions and their band.
- The prediction for a Qwen3.5 model no longer counts its draft head (the planner's own factor of 1.7), which no path drafts with yet; only Ibis's path counts it.
- `fit --json` has `tokens_per_second_p10`, `tokens_per_second_p90` and `prefill_tokens_per_second`.
- Every path is sized by the planner alone (src/plan.rs): every loader takes its plan, and each of the 765 plans recorded before the change is unchanged. A context asked for that does not fit is refused with the longest that does (`Ask for less: --context N`) on every path; before, only one path said so.
- `glyd run qwen3.5` takes the size `glyd fit` predicts for the machine: 9b on a 16 GB RTX 4080 SUPER, 27b on 24 GB cards and larger.
- `glyd-engine plancheck` (development builds) checks the planner on the machine it runs on. It saves every prediction before it measures anything: decode tokens/s per user at 1 and 8 users, prompt tokens/s, time to first token, the GPU memory the plan takes, its context, level and placement. It then measures each case with `bench`, takes peak memory from the driver, and gates each case: speed within 15%, memory never above the plan, no failed request at 85% of the planned context. It also writes a calibration record per case (GPU, class, driver, measured rates, case, predicted, measured). A decode step is predicted per GPU class: a floor per layer (by its width) plus the weights' and the keys' and values' bytes, each at its own share of the measured memory rate. A prompt token is its products at a share of the tensor rate, plus a time per layer and its attention reads. A class with records (calibration/records.jsonl: the RTX 4080 SUPER's, the A100 SXM4 40GB's and the A10's so far) is fitted on its own records. A class without records takes the fit of the other classes with the same kind of memory (HBM or GDDR), with the error that leave-one-class-out scoring gives it. `plancheck --score` prints both errors per class. On a model's first load on a GPU, `run` and `serve` time one reply (a 512-token prompt and 33 tokens made) and keep it. From then on, `fit` says whether a prediction comes from runs measured on this GPU or from a class prior, and gives that prior's error. Part of #150.
- README: supported models are listed as model families with their compression levels, and the hardware table lists platforms and multi-GPU setups separately.
- Pack-format compatibility (R10): every saved format Glyd has written is held in `tests/data/packs` (16 small saves, 1.71 MB: glyd-v1 to glyd-v7, every layout and level, now with glyd-v2's experts, glyd-v5's packed table, glyd-v7 at penguin and the exact four-bit i4x), and each that holds a model is run on the CPU reference on every merge, its logits held to a digest recorded for it (`glyd-engine packcheck`); on the GPU job the same saves are decoded by the GPU library and held to the same digests (`packcheck --gpu`). A change that reads an old save to other weights or other logits fails there. `packcheck --engine` makes the formats the engine loads a downloaded or cached directory in (glyd-v7 at penguin, kestrel, linnet, wren and hummingbird) from random models of the families published in them, loads each from the saved directory and holds it to the bits of the same model packed as it loads. The GPU job now runs `packcheck --engine` on every merge as well; a format whose digest is not recorded fails it by name with the command that records one. Part of #231.
- Serving on the description executor's paged cache (Gemma 4, the Qwen3.5 layout, Muse Spark, Nemotron-H): a sequence sent back for room is now swapped to the computer's memory and copied back when there is room, rather than run again from its tokens, where its bytes over the link cost less than its recompute at the rate the prompt passes ran at (R4d). It goes on with the same cache bit for bit, its recurrent states too, so no token is run twice and a reply under preemption is the reply alone when prompts run one a pass. The copy back runs on a stream of its own beside the other sequences' steps. The swap area is pinned as needed, up to twice the GPU cache it backs and no more than the computer has free after the experts' memory and a 6 GiB margin; where it is full a sequence is run again from its tokens as before. `/stats` gives the sequences swapped (`swapped`) beside `preemptions`. Part of #328.
- The GPU library has a prompt attention that reads the lossless 12-bit KV pages where they are (`glyd_gpu_kv_prefill`, C API 19): a chunk's rows over its sequence's cached prefix in the pages and over the chunk's own bf16 rows, causal, for heads of 128, 256 and 512, any number of query heads a kv head, a sliding window, bf16 or fp32 scores, soft-capping and attention sinks. Nothing is unpacked to bf16 first. On an RTX 4080 SUPER, a chunk of 256 rows at gemma-4-12B's shapes after 1,024 / 4,096 / 8,192 tokens: its sliding layers' attention 0.18 ms where unpacking the pages and Gemma 4's kernel take 0.23 (bf16 pages: 0.19); its global layers' 0.47 / 1.65 / 3.26 ms against 0.51 / 1.72 / 3.35 (bf16 pages: 0.49 / 1.70 / 3.30). `kvshapes` holds it to attention on the host from the same values. Part of #332.
- `glyd-engine kindcheck` (development builds): every layer of the random models of Gemma 4, the Qwen3.5 layout, Nemotron-H, Muse Spark, Kimi-K3, GLM-5.3-Flash and DeepSeek-V4 run by the engine's CUDA kernels against the CPU f32 reference of its layer kinds, kind by kind (each body on the GPU's own inputs; the norms and residual rules between them), at the lossless level, in about 17 s on an RTX 4080 SUPER; the GPU job runs it. The worst differences there, over the reference's largest value: attention 5.4e-3, latent attention 1.1e-2, DeepSeek-V4's compressed attention 7.3e-3, the linear attentions and Mamba-2 up to 2.1e-2, MLPs 6.1e-3, mixtures of experts 9.9e-3, the norms and residuals 1.6e-2; a row whose expert or indexer choice was within 1e-2 of a tie and went the other way is named and not compared (3 of 3,640 rows).
- The CPU reference of the layer kinds picks the tokens a latent attention's indexer keeps (GLM-5.3-Flash's pooled keys: the best pools and the incomplete last pool), so a GLM-5.3-Flash layer past its indexer's budget is computed instead of refused; and the attention kind names its bf16 rounding points (transformers' eager scores and rope for Gemma 4, the SDPA form for Muse Spark, FlashAttention's probabilities for the Qwen3.5 layout and Nemotron-H), so the reference is held to what the engine computes: with its rope in bf16 arithmetic as transformers' eager form has it, on the same RTX 4080 SUPER Gemma 4's attention is within 3.1-4.1e-3 of the reference (6.9e-2 with the scores rounded alone), and Muse Spark's within 2.1-3.5e-3 with its own rounding points (1.8e-2 with FlashAttention's). Part of #135.
- One attention operation for every dense-attention model on the description executor (Gemma 4, Qwen3.5 and Qwen3.8 dense, Nemotron-H, Muse Spark): its head width, heads, norms, rotary, window, scale, soft-cap, output gate and rounding points come from the model's layer kinds, and one set of kernels (heads of 64, 128, 256 and 512) runs it.
- A prompt chunk of heads of 256 and 512 over 12-bit KV pages reads them where they are (`glyd_gpu_kv_prefill`) instead of unpacking them to bf16 first, and a decode row over bf16 caches takes the 12-bit pages' decode kernel (`glyd_gpu_kv_decode_bf16`, as prompts take `glyd_gpu_kv_prefill_bf16`; C API 20), in an instance of its own that reads a page's keys and values at once: the same kernels, tiles and sums on either cache, so a reply over 12-bit pages is the bf16 reply token for token (`glyd-engine kvshapes` holds a batch of sequences in one call to each alone and to the pages, bit for bit; `glyd-engine attndecode` times a call). Logits move in their last bits from before (sums in another order), within the reference's bounds.
- A Mamba-2 hybrid's attention layers (Nemotron-H's) keep half the GPU memory a token they did: their keys and values are held apart, where a second buffer of the same size was made and never read. Part of #135 and #141.
- The expert cache reports what each mixture-of-experts layer did in every step: experts asked for and found on the GPU, misses copied or computed on the CPU, the CPU's pairs, the bytes read from the computer's memory and the time spent waiting. `/stats` adds an `"experts"` list, one entry a layer, once a model with experts in the computer's memory has run.
- A step of many users reads each missed expert once: Kimi-K3's and DeepSeek-V4's FP4 experts and every family's hummingbird experts computed on the CPU are read once for all the rows routed to them, and DeepSeek-V4's release experts can now be computed on the CPU at all (before, every miss was copied to the GPU). On an RTX 4080 SUPER with random models at the release's widths larger than its memory (18 GB), the bytes read for a step's misses equal the missed experts' bytes at 1, 8 and 32 users, and the CPU's share takes 28-36% off a step at one user and 34-54% at eight.
- The choice between copying a missed expert and computing it on the CPU counts its rows (the first row of an expert costs its bytes, each further row only its arithmetic, both measured as the model runs), and a step whose misses outnumber the GPU's free places is copied in waves where that is quicker: DeepSeek-V4 at 32 users on the same RTX 4080 SUPER and random model, 286 ms a step against a median of 334 before. Part of #327.
- A model's `config.json` is read once into one typed config, which `fit`'s planner, `run`'s refusals, the description loaders, every family's own reader of the file, `costs` and the end-token lookups share: the families' names for one setting (`num_experts`, `num_local_experts`, `n_routed_experts`; a release's `quantization_config` at the top or in its text model) are read alike everywhere, and a shared key of the wrong type is refused with the key named (`config.json: num_hidden_layers = "eight": ...`).
- Tensor names come from one table per naming convention (Hugging Face's Llama-style names with Qwen's, Gemma's, Kimi-linear's and Muse's parts; DeepSeek's V3-style and release names; Nemotron-H's). A Hub-format directory whose checkpoint lacks tensors its `config.json` describes is refused at load with how many are missing, the first of them and the convention, where the load stopped at the first one before. Part of #136.
- Qwen3.5 and Qwen3.8 dense (the Qwen3.5 layout) can keep their full-attention layers' keys and values in 12-bit lossless pages too (`GLYD_KV=lossless`, opt-in), at 76.7% of bf16's bytes a token. On an RTX 4080 SUPER, Qwen3.5-0.8B's prompt pass read back 6.3 million values bit for bit, and its greedy reply matched for 8 of 32 tokens: the decode attention's sums are the library's, and a small model's near ties turn on them.
- Gemma 4 on 12-bit KV pages (`GLYD_KV=lossless`) at bf16's speed. On an RTX 4080 SUPER (gemma-4-12B at wren), one user's decode step at 1,024 tokens takes 12.55 ms against bf16 pages' 12.53, and at 8,192 tokens 13.06 ms against 13.72. Four users decode 294 tokens/s against 299, where they decoded 249. The pages' room for values outside their windows holds long prompts: at 8,192 tokens pages had been made void.
- When Gemma 4's 12-bit KV pages run out of room in their pools (`GLYD_KV=lossless`), the scheduler no longer ends the running replies with an error: it takes the step back for the requests that hit it and runs them again from their tokens, alone if hit again. Only a request too large for the pools even alone ends, with "the lossless KV cache cannot hold this request, even alone". On an RTX 4080 SUPER, four users with the pools made too small for all at once had 2 steps taken back, and every reply was token for token the one it gives alone.
- Gemma 4 can be served on 12-bit lossless KV pages: `GLYD_KV=lossless`, where the server has no draft model. The first run makes the model's KV tables (about 5 s on an RTX 4080 SUPER) and keeps them in Glyd's cache; the plan counts the pages' bytes, so a cache of 3.9 GiB in bf16 is 2.9 GiB. It is opt-in.
- `glyd run MODEL:LEVEL --yes --prompt TEXT` reads its prompt again: `--yes` took the next flag as its value, so the run found no prompt.
- A level's tag is the level asked for, `:penguin` too: a tagged model that does not fit goes to the degrade ladder, which asks, or with `GLYD_DEGRADE=no` refuses and names the steps. Before, `:penguin` was read as no tag, and the planner loaded a lower level without a word.
- The ladder takes a shorter context at a level before a lower level. On a 16 GB card, gemma-4-12B at kestrel with `--context 262144` now loads at kestrel with 131072 tokens (one step, no cost in speed), where it went to linnet.
- `fit` lists each level once: a local DeepSeek-V4 release showed its penguin row twice.
- The GPU library's lossless decode attention reads a sliding window's tokens alone (`glyd_gpu_kv_decode_from`, C API 18): pages before the window's first token are not read, and that page's earlier tokens count for nothing. `kvshapes` checks windows from inside a page, from a page's first token, the last token alone and none, at head dimensions 256 and 512, against attention on the host (on an RTX 4080 SUPER: every value within its bound).
- `fit` and `run` price the ladder's steps on the same shape of the model (its tensors' headers where they can be read): `run` asked or did not ask where `fit` said the opposite (a DeepSeek-V4's experts in the computer's memory: 34% slower in `fit`, 21% in `run`).
- A model the engine runs as a description, and holds paged, replied wrongly to a prompt given outside the scheduler (`reply`): its sequence's block tables never grew, so every token was written to one block. They grow as the scheduler's do.
- Gemma 4's keys and values can be held in 12-bit lossless pages on the description executor, from per-layer tables made on the model's own keys and values (`glyd-engine kv12cal`, development builds). On an RTX 4080 SUPER, gemma-4-12B at kestrel: the prompt's pass reads back the plain bf16 cache's values bit for bit (180 million values, none differ), at 75% of bf16's bytes a token. Decode attention over the pages rounds each score to bf16 as Gemma's kernel does. Serving takes them where `GLYD_KV=lossless` asks for them and the plan finds that they reserve no more than bf16.
- A request with a repetition, presence or frequency penalty, a logit bias, or tokens held back until `min_tokens` (and a top-k of 1 to 64, or greedy) no longer reads its whole logits row each token: the engine reads the changed tokens' own logits on the GPU and draws from those and the row's 64 largest, which gives the token the whole row gives (else the row is read as before). Qwen's generation defaults carry a repetition penalty. On an RTX 4080 SUPER, gemma-4-12B at wren with 8 such requests at once made 220.7 and 229.0 tokens/s in all where it made 215.5 and 222.7.
- The reference backend builds DeepSeek-V4's compressed attention through the layer-kind seam, as its model already ran it.
- A release on a driver older than 580 (which reports CUDA 12) says, in `run`'s and `serve`'s first lines and in `fit`, that it runs its CUDA 12 kernels and GPU library and why, and that they measured as fast as the CUDA 13 ones (gemma-4-12B at wren on an RTX 4080 SUPER, every load of the bench's gate suite within 0.3%); before, it changed to them without a word.
- `glyd serve MODEL --with MODEL2` serves two models from one process on one GPU, MODEL2 on `--with-port N` (else the next free port after MODEL's). Each has its own server, scheduler, requests, figures, failure and `/v1/glyd/info`. The first loads as it would alone and takes up to half of the memory left for its sequences; the second then loads in what is left. The status file says ready when both serve; a model that fails to load or to start its server ends the start of both, and a GPU error after which the GPU cannot be used ends the process. On an RTX 4080 SUPER, gemma-4-12B at wren with Qwen3.5-0.8B, in either order, serve from one process (9.5 GiB of the GPU); two gemma-4-12B do not fit and the start ends with the reason.
- A model on the description executor's single-GPU route writes the weights it holds into the plan's load report (`GLYD_PLAN_REPORT`), where it wrote none.
- GLM-5.3-Flash configs whose layers are all experts load (their two readers had disagreed over the dense MLP's slots).
- DeepSeek-V4 on the description executor is served through the scheduler: several users in one pass, where it served one request at a time (its window, compressed entries, indexer picks and attention output are each sequence's own in a pass over several). On an RTX 4080 SUPER with a random DeepSeek-V4, the scheduler's checks pass with 4 and 8 users, batched and one sequence a pass, and beside Gemma 4 in one process.
- `/v1/glyd/info` lists the engine's GPU memory by GPU under `memory.devices` (each GPU's bytes now, its peak and when); `engine_bytes` and `peak_bytes` stay every GPU's together.
- Nemotron-H on the description executor is served through the scheduler: several users in one pass, where it served one request at a time; its attention's keys and values in the paged pools; a conversation's start found by name, with its Mamba-2 states kept at boundaries (the shared starts that state snapshots gave Qwen3.5's layout). Requests to it may set `logprobs` and `min_tokens`, which were refused. On an RTX 4080 with a random Nemotron-H, the scheduler's checks pass with 4 and 8 users, paged and not; a 384-token start found by name and a second turn give the logits of a sequence run alone (0 of 4,096 differ).
- The cache's events, for a router that sends a request to the server holding its start: `GET /v1/glyd/kv/events?after=N&wait=S` gives each step's blocks stored by name (their names, the name of the block before them, their tokens) and removed, as numbered batches; the first says the cache is empty, the last 1,024 are kept, and a reader behind them is told so (`docs/serve-api.md`; the schema is part of `glyd-serve/1`). Off unless the operator sets `GLYD_ENGINE_KV_EVENTS=1`, as the events carry every caller's prompt tokens.
- Anthropic's usage reports `cache_creation_input_tokens` for a request with a `cache_control` marker: the prompt tokens it left that a request with the same start would find, less what it read (it was always 0). On an RTX 4080 with Qwen3.5-9B, a first request with a 3.4k-token cached system prompt is told 2,048 created, and the next with the same system prompt 2,048 read.
- Each served model's requests (`/v1/glyd/requests/ID`, cancel by id, the counts in `/v1/glyd/info`) and its traces' model name are its own: two models in one process no longer find or cancel each other's requests.
- Models of the Qwen3.5 / 3.8 layout (Gated DeltaNet layers beside paged attention) now find a conversation's start that any earlier request ran (Nemotron-H's Mamba-2 states are kept the same way): their states are kept every chunk of a prompt, in a pool of fixed size made at load (512 MB by default, `GLYD_ENGINE_STATE_SNAP_MB`; boundaries every `GLYD_ENGINE_STATE_EVERY` tokens, the chunk by default), under the name of the block ending there, and a request goes on from the newest such boundary whose attention blocks are held. On an RTX 4080 with Qwen3.5-9B, eight conversations with the same 4k start have their later turns' first token in 0.134 s where they took 1.141 s, and make 233.2 tokens/s in all where they made 107.7; one conversation's later turns 0.10-0.13 s where they took 0.93 s, since Qwen3.5's chat template writes an earlier reply back without the `<think>` block its generation prompt ended with. Loads with nothing in common are unchanged (`benchmarks/gpu/rtx4080-state-snapshots-2026-11-22`).
- The planner counts the second copy of a recurrent model's states kept at each prompt's end, and the pool, in the memory it plans.
- Nemotron 3 Nano's and Nemotron 3.5 Lightning's released configs load again: their `moe_shared_expert_overlap: true` (a schedule of the shared experts beside the exchange between GPUs, not arithmetic) was refused by the description builder, which the Nemotron-H executor loads from since the previous release's change; either value is now read.
- Kimi-K3's loader refuses a delta layer whose `A_log`, `dt_bias`, convolution or gated-norm tensor holds fewer values than the kernels read, or is of a type other than F32 or BF16: such a tensor would have been read past its end on the GPU. A longer one is read in its first values, as the release's `A_log` of 128 values for 96 heads is.
- An FP8 config without `weight_block_size` (scales a tensor or a channel) is refused by the description builder as GLM's loader refuses it, where it took blocks of 128.
- A side stream (the expert cache's copies) is no longer destroyed when its owner is dropped: it waits for its work and goes to the next side of its context, so a copy of its handle can never name a stream the driver reused. A hundred sides one after another make one stream (`glyd-engine bufcheck`).
- Every recent family the description executor runs (Gemma 4, Qwen3.5, Nemotron-H, Muse Spark, GLM-5.3-Flash, Kimi-K3, DeepSeek-V4) now loads from the description lowered from its layer kinds, which the description builder reads from `config.json`. The family's own reader of the config must describe the same model, operation for operation: where the two read a config differently, the model is not loaded, with the first difference named, so a kernel is never sized by one reading and fed by the other. Each lowering is checked on the released configs (whole and as a split's stages) and on the random models the GPU checks run; on an RTX 4080 every family's checks pass as before and the logits are the same.
- DeepSeek-V4 at the lossless level no longer keeps an unused copy of a layer's output-groups matrix on the GPU where that matrix was too small to be held in FP8.
- Development builds: `GLYD_ENGINE_STEP_PROF=1` prints, every 256 decode steps, the step call's time, the GPU's and the host's between steps. On an RTX 4080 with gemma-4-12B the host's time between steps is 0.3–0.4% of a decode step (`benchmarks/gpu/rtx4080-step-profile-2026-11-22`).
- The description builder reads Kimi-K3's and DeepSeek-V4-Flash's released `config.json` files, which it refused before (it had only described random models made from them): transformers' serialized generation defaults and a few training and processor keys are known to say nothing of the model, Kimi-K3's next-token-prediction layers and grouped top-k over one group are read, its routed experts as released (MXFP4 in groups of 32) are named with their scales, and DeepSeek-V4's DSpark drafter settings are read as the drafter's. Any other quantization is refused with what differs.
- Tests: the released configs of gemma-4-12B-it, Kimi-K3, DeepSeek-V4-Flash and Qwen3.8-27B describe their checkpoints' tensors exactly (from the Hub's safetensors headers), less the vision and audio towers and the next-token-prediction layers; every fixture config describes (Ibis's too, since R3d); and a GGUF's description is its Hugging Face twin's.
- The GPU driver is called from the device layer alone (`src/dev.rs`); a test fails where another file calls it. A buffer belongs to the context it was made in: it is read, written, zeroed and freed there whichever context is current on the thread, so a model split over GPUs or a second model in the process frees its own memory from any thread.
- Device functions that could cause undefined behaviour from safe code are `unsafe` with their contracts (a raw device address, a graph replay, an event handle another thread uses), copies to and from device memory take plain number types only, and a stream or a buffer can no longer be forged from an arbitrary address.
- Kernel launches are type-checked: `build.rs` reads every kernel's signature in `kernels/*.cu` (280 kernels, those that C macros make included) and gives each a Rust type with its arguments' types, so a launch with an argument of the wrong type does not compile. Every launch in the engine compiled as it was: none had a wrong type.
- On an RTX 4080 with gemma-4-12B, decode and prefill speed are unchanged (within 0.2% on every figure of the gate suite; `benchmarks/gpu/rtx4080-device-seam-2026-11-22`).
- `glyd-engine cb2prefill` took its formats by the pack's letters alone and refused its own default; it takes the names its help gives.
- A prompt finds the start it shares with any earlier request, whether or not a sequence still holds it, on the models the description executor serves with paged keys and values (Gemma 4, Muse Spark): the executor's blocks are found by what they hold (a name for each full block of 16 tokens, of its tokens and all before them), and a block no sequence holds stays until its memory is needed, the oldest first. So a conversation's system prompt is shared with a new conversation after the first has grown far past it or has ended, a conversation whose slot was taken finds its own blocks at its next turn, and a sequence sent back to wait for memory does not run its prompt again. On an RTX 4080 with gemma-4-12B, a new conversation that begins with 4k tokens the server has run before has its first token in 0.05 s alone and 0.21 s with seven others, where it took 1.09 s and 3.44 s, and eight such conversations of 4 turns make 291 tokens/s in all where they made 245 (`benchmarks/gpu/rtx4080-blocks-by-name-2026-11-22`).
- A block's name is the first 16 bytes of SHA-256 over the name of the block before it and its 16 token ids (`kv::block_hash`).
- A request that begins as another one does shares that start instead of running it again, on the models the description executor serves with paged keys and values: it names the other sequence's blocks (whole blocks of 16 tokens; the other may be finished and kept, or still running) and runs only the rest, in a slot of its own, and neither loses anything. A request whose start another is still running waits for it, while at least a chunk of the start is left to run, and then shares it. On an RTX 4080 with gemma-4-12B, eight requests with the same 4k start arriving together at a server that has not seen it have their first token in 1.37 s where it took 5.0 s, and make 298 tokens/s in all where they made 95; and eight requests whose 4k start the server holds make 340 tokens/s where they made 213, since they hold the start once and all fit (`benchmarks/gpu/rtx4080-shared-starts-2026-11-22`). Gemma 4 and Muse Spark share any start, from a sequence that has grown no more than a chunk past it (their sliding layers give back the blocks before); the Qwen3.5 layout shares a prompt another request has run to its end. Requests share only within their cache scope (`cache_salt`). `GLYD_ENGINE_KEEP=0` turns it off.
- A kept sequence that a request begins like but cannot go on in (a cut its sliding layers no longer hold, a recurrent model with no state kept there) is left as it is while a slot is free, for its own conversation's next turn.
- `glyd-engine bench` has requests that begin alike (`--loads same4k+250ms:8`, `--suite shared`).
- Anthropic's `cache_control` has an effect: what a request with a marker leaves in the cache is held before other requests' for the marker's time (5 minutes, an hour with `ttl: "1h"`) when the server needs a place, and never keeps a request waiting. Any request can ask the same with `cache_pin_seconds`.
- A Qwen3.8-Flash-Next config whose n-gram embedding sizes make no embedding (an n-gram size of 0, sizes whose product does not fit) is refused in words; an n-gram size of 0 was a panic in a development build (found by the fuzzer).
- A request's usage can say how many of its prompt tokens the server found in its cache and did not run again: `prompt_tokens_details.cached_tokens` on the OpenAI chat and completions endpoints (where there are any), `input_tokens_details.cached_tokens` on the Responses API, and on the Anthropic messages endpoint `cache_read_input_tokens` with `input_tokens` the rest, as Anthropic's API counts them (in a stream, in `message_delta`). It is told to a request that has a `cache_salt`, and to every request where the server's operator sets `GLYD_ENGINE_CACHED_USAGE=1` (all callers one user); otherwise the count stays 0, as it was. The server's own count of the tokens found follows the same rule: `/stats` has `prefix_hit_tokens` and `prefix_hit_rate_percent` null and `/metrics` has no `glyd_prefix_cache_hit_tokens_total` unless the operator sets it (they were always there before; `glyd-engine bench` sets it for the server it starts).
- `cache_salt` (vLLM's request field, refused before) gives a request a cache scope: it finds in the cache only what requests with the same salt left, and what it leaves is found by them alone, on every endpoint. Callers who share a server and must not learn how each other's prompts begin each use their own.
- Mamba-2 has a CPU reference among the layer kinds, so Nemotron 3's model description is checked by its logits and not only by its tensors' names: on a random model the reference is within a KL of 1.1e-5 of the logits the engine recorded on an RTX 4080 SUPER, and the GPU job now holds the engine to a fixture the reference recorded (`tests/logits/nemotron-h.json.gz`).
- A conversation's next turn no longer runs from its first token on the models the description executor serves (Gemma 4, Qwen3.8 dense, Muse Spark, Kimi-K3, GLM-5.3-Flash). A finished request's keys, values and states stay in its slot, and a request that begins with its tokens goes on from them: from everything the slot holds where the turn sends the whole reply again; from wherever it leaves the earlier tokens on Gemma 4 and Muse Spark; from the prompt's end on the Qwen3.5 layout (a template that drops the thinking, a reply asked for again with more after the prompt). Kept slots never keep a request waiting: with no slot or no room free the oldest is emptied. On an RTX 4080 with gemma-4-12B, a conversation's later turns reach their first token in 0.08 s where they took 0.34 s (1k-token prompts) and in 0.09 s where they took 1.17 s (4k), and eight conversations at once make 47% more tokens/s in all (benchmarks/gpu/rtx4080-kept-sequences-2026-11-22). `/stats` and `glyd-engine bench`'s `prefix_hit_rate` count the prompt tokens found. `GLYD_ENGINE_KEEP=0` empties a finished request's slot at once, as before.
- `GLYD_ENGINE_BATCH_PREFILL=0` (every reply the reply alone, bit for bit) now holds past 16 sequences that decode together too: their rows run in passes of at most 16, the most at which the kernels give each row its own pass's bits.
- Nemotron 3 (`nemotron_h`) has a model description built from its `config.json` like the other recent families: Mamba-2, attention without a position embedding and the latent mixture of experts as layer kinds, and a weight map that names the released checkpoint's tensors exactly (tested against Nemotron 3 Super's tensor list, shapes included).
- A reply no longer stops while the prompt of a request that came in is run: on the models the description executor serves several sequences of (Gemma 4, Qwen3.8 dense, Muse Spark, Kimi-K3, GLM-5.3-Flash), a round of the scheduler is one step of the replies' next tokens and the prompts' chunks together. On an RTX 4080 with gemma-4-12B and eight requests coming in one after another, the longest gaps between a reply's tokens (the 99th percentile) go from 282 to 144 ms with 1k-token prompts and from 465 to 168 ms with 4k-token ones, with the prompts' first token and the tokens/s in all the same or slightly better (benchmarks/gpu/rtx4080-one-step-round-2026-11-22). What it costs: a token made in a step of more than 16 rows is computed by another kernel than the same token alone, so a reply under load can differ from the same request alone in its last bits and, where two tokens are nearly tied, in a token (measured on gemma-4-12B: a KL of 0.002 to 0.005 from the reply alone, the rounding of bf16 values; a decode step of more than 16 sequences already did this). `GLYD_ENGINE_ONE_STEP=0` gives the earlier round; with `GLYD_ENGINE_BATCH_PREFILL=0` as well every reply is the reply alone, bit for bit, while 16 sequences or fewer decode.
- `glyd-engine roundcheck` measures that: a sequence's logits by what its step holds beside it, against its row alone. In the GPU job it requires that what the other sequences hold never changes a row and that a step of 16 rows or fewer gives every row its own pass's bits.
- A model that had replied before it was made a server's step kept that reply's tokens in its first sequence, and the scheduler's first request then failed ("a chunk at 0 of sequence 0, which holds N"); the step's sequences now begin empty. Found by the two-models check on Muse Spark and GLM-5.3-Flash.
- `glyd-engine bench` has loads whose requests begin one after another (`--loads 4k+250ms:8`, `--suite arrive`), which is where a server's handling of prompts that come in under load shows.
- `glyd-engine bench` has conversations too (`--loads 1k*4:8`, `--suite chat`): every later turn resends the conversation, and the result has the later turns' first token (`ttft_later_s`) and the share of prompt tokens the server found in its cache (`prefix_hit_rate`).
- A request that fails because the engine failed is answered 500 (`server_error`) on the OpenAI endpoints, where it was answered 400 as if the request were at fault; a request's own mistake (a prompt the cache does not hold) is answered 400 on the Anthropic, Ollama and Responses endpoints, where it was 500.
- A server whose GPU gives an error after which its context cannot be used again (an illegal address in a kernel, a launch that failed, an uncorrectable memory error, the GPU gone) tells its requests, then ends with status 4; the service starts the model again at the next request for it. Before, it went on and failed every request that came.
- Errors of the driver and of the GPU library carry their status and their kind inside the engine (out of memory, no driver, a lost context), and `run` no longer tells them apart by their words.
- Inside the engine, what a served model counts and keeps (its scheduler's figures, its metrics, its engine's first failure, what `/v1/glyd/info` says of it) belongs to a runtime context of its own and no longer to the process, so a process can hold two models: each one's `/stats`, `/metrics` and `/v1/glyd/info` are its own. `glyd serve` serves one model a process, two with `--with`.
- When a model does not load at the level asked for, the degrade steps are fixed, printed and priced: a shorter context (to the floor), experts in the computer's memory, the last layers' dense matrices there too (one GPU, Kimi-K3 and Muse Spark), then a lower level, then a refusal (the KV cache has one type in this engine, and `fit` says so). `glyd fit` prints the ladder with each step's cost in speed and in `--json` (`degrade`). `glyd run` says the steps in its first lines and asks before a step that costs over 30% of the speed or lowers the level; `--yes` or `GLYD_DEGRADE=yes` takes them, `GLYD_DEGRADE=no` refuses, and `serve`, the service and a run with no terminal never stop for an answer: without `--yes` they refuse (status 3, as before) naming the steps.
- One probe of the memory a process can still take (`offload::host_memory`): it reads the nearest cgroup limit from the process's own cgroup up, so a systemd unit's MemoryMax (a CI runner's) counts; `fit`, `run` and `glyd doctor` use it, and Ibis's server lost its copy. Under a 3 GB limit `fit` plans with 3.0 GiB, where it took the machine's 55.9.
- Nemotron-H now runs only on the executor that reads its description: the hand-written engine and the `GLYD_NH_DYNAMIC` switch are gone, and the `nh*` developer commands run on the executor.
- Anthropic API: a reply to a request for thinking begins with its thinking block, whole and streamed, empty where the model wrote no thinking; before, such a reply could have no content block at all.
- Qwen3.5/3.6/3.8 dense run only on the description executor: the hand-written engine (`model35.rs`) and its `GLYD_Q35_DYNAMIC=0` switch are removed (R3b, #137), after the parity check found the two paths' logits the same bits at penguin, kestrel, linnet and wren. Its kernel table and packed weights stay, as `kern35.rs`; the development commands `generate`, `check`, `bench` and `sampletime` on a Qwen3.5 model run the description executor, and `dump35` (the old engine's layer-by-layer dump) is gone.
- `fit` and `preflight` size a model from its checkpoint's file headers before anything is downloaded: the shards' safetensors headers by two range requests each (kept in the cache by repo and commit), a GGUF's tensor table, or a directory's (`src/sizes.rs`). Tensors are classified by name (embedding, head, attention, MLP, routed and shared experts, vision, multi-token prediction); the planner's shape counts each part from its own tensors (a vision tower left out, the prediction head only where the model drafts with it) in place of config.json's estimate, and the dynamic families (Kimi-K3, GLM-5.3-Flash, DeepSeek-V4, Muse Spark) are planned over their GPUs, Kimi's expert cache included, before their files are here, to the same plan their files give.
- A served model whose keys and values are paged (Gemma 4, Qwen3.8 dense, Muse Spark) never fails an admitted request for lack of memory: the context a request may use is the smaller of `--ctx` and what the GPU's pages hold for one sequence alone (`/v1/glyd/info`'s `limits.context_tokens` says which), a reply that reaches it ends with `length`, and a sequence sent back for room always runs again.
- Short names pick the size for the machine: `glyd run gemma4` (also `serve`, `fit` and `pull`) takes the largest size of the family whose plan, the one `glyd fit` shows, reaches 10 tokens a second and 8,192 tokens of context on this computer, and says which and why in one line; `gemma4:31b` or `gemma4:31b:wren` is taken as it is, `gemma4:wren` asks the level of every size, and where no size reaches the floors the fastest that fits is taken (or the refusal says why for each). Tested for six preset machines against `fit`'s own prediction (`tests/names_by_plan.rs`).
- DeepSeek-V4, GLM-5.3-Flash and Muse Spark run at penguin with their experts in the computer's memory where their GPUs do not hold them, a cache of the busiest on the GPU (R12): DeepSeek-V4's FP4 experts each in a place of their own, GLM-5.3-Flash's FP8 experts as released each packed on its own (its places at the largest expert's bytes, each place's heads pointed at its own bytes on the GPU after a copy), Muse Spark's lossless experts cut from their stack's one pack (each place its own block entries, multiplied by the GPU library's new `glyd_gpu_mma_moe_placed`; C API version 17), the misses copied in. The expert cache is now a property of the MoE layer of the dynamic route (`MoeLayer::with_cache`). Checked on an RTX 4080 with random test models (the GPU job repeats it): with the experts in the cache every logit is the same bits as with them all on the GPU for DeepSeek-V4, GLM-5.3-Flash at a block level and Kimi-K3; for GLM-5.3-Flash's FP8 experts and Muse Spark's, the same bits on a short prompt and within 0.05 of a logit on a longer one (the cache's calls are smaller than the resident pass's, and the GPU library adds a product's sums in an order that turns on the call's size).
- Where even a token's experts do not fit beside a model's other weights on one GPU, `run` keeps the last layers' dense matrices in the computer's memory as well (Muse Spark's attention and latent projections, Kimi-K3's delta attention), copying each into one GPU slot just before it runs. Each such layer costs its bytes over the link every token, and the plan and the run's first lines say so. Checked on an RTX 4080 with random Muse Spark and Kimi-K3 models: the same bits with two layers held this way.
- The hummingbird level (routed experts at 3 and 2 bits by use) for Kimi-K3, DeepSeek-V4, GLM-5.3-Flash and Muse Spark, with no Python step: `glyd-engine calibrate-experts MODEL usage.json` counts each expert's use over the calibration corpus on the engine, `glyd-engine pack MODEL DIR --layout hummingbird --usage usage.json` codes the experts in Rust (a blocked Hadamard rotation for any width, a codebook a row) and copies the rest of the release, and `run`, `serve`, `preflight` and `fit` take the directory (its experts on the GPUs or, where they do not hold them, in the expert cache). `fit` plans GLM-5.3-Flash at 115.7 GiB, DeepSeek-V4-Flash at 106.2 GiB and DeepSeek-V4-Pro at 570.1 GiB this way.
- Hummingbird directories of Kimi-K3, DeepSeek-V4, GLM-5.3-Flash and Muse Spark run with their experts in the computer's memory, a cache of the busiest on the GPU and the CPU computing the rest, and with the experts the memory does not hold read from the disk as the router asks for them. `fit` plans GLM-5.3-Flash at hummingbird on a 16 GB or 24 GB card this way and DeepSeek-V4-Flash on 24 GB; Kimi-K3's weights besides its experts (about 28 GB lossless) need a 48 GB card. Checked on an RTX 4080 with a random DeepSeek-V4: the cache gives the same bits as every expert on the GPU where each expert a call asks for has a place there; the pairs the CPU computes differ from the GPU's in their rounding (not yet measured on a released model).
- Gemma 4 runs only on the description executor: the hand-written engine (`model_gemma4.rs`'s `EngineG4`, its drafter) and its `GLYD_G4_DYNAMIC=0` switch are removed (R3b, #137), after the parity check found the two paths' logits the same bits. Gemma 4's config, packed weights and kernel table stay, as `gemma4.rs`; the development commands `g4check`, `g4score`, `g4prefill` and `g4spec` drive the description executor (drafting through its draft model), and the fp32-residual kernels of `GLYD_G4_PRECISE` are gone.

## v0.34.2 — 2026-11-22

- `glyd-gpu` is on PyPI again at this version: v0.34.1's wheels were not published because their install check failed. v0.34.1's refusal of a model that fits nowhere also answered for the machine (no GPU, a driver too old) in the planner's words before `run` could say it in its own; a machine's problem is `run`'s to say again ("no NVIDIA driver was found on this computer"), and the early refusal is for a model that does not fit.

## v0.34.1 — 2026-11-22

- `glyd run`, `serve` and `preflight` without a level load the level `glyd fit` plans for Qwen3.5 to 3.8 too (Qwen3.8-27B on a 24 GB card is linnet; it was refused as penguin, a level that family does not run at), and refuse a model `fit` fits nowhere with fit's reason before anything is downloaded.
- Windows: the free space of a disk is read (`GetDiskFreeSpaceExW`), so a download larger than the disk is refused before it starts, as on Linux; before, the M1 gate's 250 GB machine downloaded GLM-5.3-Flash until its disk was full.
- The M1 gate on Windows (AWS A10G, Windows Server 2022): install in 7 s, Gemma 4 12B at penguin and Nemotron 3.5 Lightning at wren load the plan `fit` printed, valid JSON, no Python (benchmarks/gates/m1-2026-11-21/windows). `m1-gate.ps1` works under Windows PowerShell 5.1 (argument quoting, native stderr, a case-insensitive name).
- Release builds: the GPU library and the engine's compiled kernels are taken from the Actions cache where their sources did not change (keyed by them; a tag builds everything fresh), the engine's nvcc compiles two architectures at once (`GLYD_ENGINE_NVCC_THREADS`), and the Windows build is three jobs side by side (the two DLLs and `glyd.exe`, then the check and the zip) with only the compiler and runtime of each CUDA toolkit installed. The Windows check no longer fails on `glyd doctor`'s exit code on a runner with no GPU, and a release whose Windows build failed still gets its Linux engine bundles attached (v0.34.0's were attached by hand). The install check waits for the release's files.
- Windows x86_64 (preview): the release has `glyd-engine-vX.Y.Z-windows-x86_64.zip` (`glyd.exe` with the engine linked, the CUDA 13 and CUDA 12 GPU library DLLs) and its sha256, which `irm https://getglyd.com/install.ps1 | iex` installs. v0.34.0 has none: its build passed but its check failed on `glyd doctor`'s exit code on a runner with no GPU.

## v0.34.0 — 2026-11-21

- The engine runs Gemma 4 on Blackwell consumer GPUs (RTX 50 series): `g4_add_norm` needed more registers than a 1,024-thread block has on sm_120 ("too many resources requested for launch"); kernels.yml now fails on any kernel past 64 registers without launch bounds.
- With the Rust install alone (no vLLM), `glyd run` uses the engine on every GPU it supports, not only the measured ones; the refusals' "full glyd" line installs with `GLYD_WITH_VLLM=1`.
- `glyd run`, `glyd serve` and `glyd preflight` without a level tag now load the level `glyd fit` plans for the machine. Before, a Gemma 4 model or a model on the dynamic route took the lossless level, so Gemma 4 12B on a 16 GB card, or Nemotron 3.5 Lightning on an 8 GB card, was refused although `fit` showed a plan that fits.
- The aarch64 release build's CUDA 12 kernels leave out Jetson Thor (sm_110), which only CUDA 13 targets and which no driver reporting CUDA 12 runs. Before this, the aarch64 release build stopped because CUDA 12 had no sm_110.
- Forced tool calls in the XML, GLM, DSML and Atem formats limit a parameter given only an `enum` (or a `const`) to one of its values as text. The reader takes such a parameter as text, and before this a model could write the value in JSON quotes, which the reader kept as part of the value.
- Server: the connections are tasks of an async front end (tokio) and no longer a thread each, with no cap on how many (it was 64): a thousand streaming connections at once are answered, on a scheduler over a CPU fake model, with no error (a test). Every bound and time of the request's reading and every check of the server (Host and Origin, the key, drain) stand; `Connection: keep-alive` is kept for an answer with a length; a client that disconnects ends its sequence; a slow reader holds back its answer's thread and not memory. Every API front end now asks the engine through one request-level interface (`engine_api.rs`: submit, stream, cancel, stats). `/v1/glyd/info` says `max_connections: null`. A request with a repeated or non-numeric Content-Length, or a Transfer-Encoding, is refused 400 (never read as one thing here and another by a proxy); what a client sends while it is answered is held to 64 KiB; request bodies share a 1 GiB budget; 50,000 connections and 8,192 requests in flight are the bounds past which the next is answered 503.
- The engine no longer refuses aarch64 Linux (GH200, GB200, DGX Spark, Jetson Thor, Arm workstations): an Arm computer is planned as an x86_64 one and gated only by its GPU (compute capability, driver, and the measured-GPU list, which names no Arm-hosted GPU until one is measured). Kimi-K3's experts computed on the host (MXFP4) have a NEON kernel; every other expert format already had one, and all are checked against the scalar kernel on the aarch64 CI runner.
- The user guide has an API reference and a page on the background service, both built from `docs/serve-api.md` and `docs/service.md`; a page on the M1 gate that names every step of `benchmarks/gates/m1-gate.sh` (a check fails the build if one is missing); and a copy of the guide for each release at `/guide/vX.Y.Z/`.
- The model manifest (`glyd-engine/models.json`) says for every model its license, whether the Hub gates it, and the record in `benchmarks/` or `research/` where the engine ran it (`null` where none); a test fails if an entry lacks one. The guide's catalog page has the process.
- Windows: `glyd doctor` says when a GPU runs under WDDM (the display driver model: an allocation past the card's memory is given system memory without an error, and the run is many times slower than the plan says) and the setting that stops it (NVIDIA Control Panel, CUDA - Sysmem Fallback Policy: Prefer No Sysmem Fallback); plans on such a GPU keep 1 GiB more free (`plan::WDDM_EXTRA`, a first figure to be set from a measurement on a Windows GPU). Unit-tested; not run on Windows.
- `glyd-engine supports MODEL[:LEVEL]` answers from the same table as `fit` and `run`: every family the engine runs (Qwen3, Qwen3.5 to 3.8, Gemma 4, GLM, Kimi, DeepSeek, Muse, Nemotron), at a level where one is given (`--lossy` is `:kestrel`). A level the family does not run is refused with the levels it does (`Qwen3.5-9B (Qwen3.5) runs at the kestrel, linnet and wren levels in this engine, not penguin`); it used to refuse every model that is not Qwen3, and took `MODEL:LEVEL` as a directory name.
- The GPU job runs the client matrix against a random model made in the job (`logitsmodel qwen35 DIR --servable`: Qwen3.8's layout with a character-level tokenizer and its chat template, `tests/clients/tiny_check.py`): the OpenAI SDK (chat, streams, JSON schema, forced tool calls, Responses), the Anthropic SDK, the `ollama` library and LangChain, checking what holds whatever the weights write.
- `preflight` and `fetch` read the capability table (`src/support.rs`) first, as `run` and `serve` do, and every path takes its context limit and default from it: a kind or level the engine does not run, and a context past what the family or the model has, are refused in the same words by `fit`, `run`, `serve`, `preflight` and `fetch`. A test runs every machine preset against every family's fixture at every level and requires `fit` and `run` to give the same refusal or the same plan.
- Releases are signed. Each tarball and wheel carries GitHub build provenance and an SBOM attestation, and each tarball and the `SHA256SUMS` lists a keyless Sigstore signature, made by the release workflows; `docs/verify-releases.md` says how to check them. From release 0.34.0, `install.sh` checks the signature of the tarballs it installs and refuses one that is unsigned or altered (`GLYD_SKIP_VERIFY=1` installs without the check).

- Traces: OpenTelemetry spans per request (`glyd.request` with `glyd.queue`, `glyd.prefill` and `glyd.decode`), sent to an OTLP collector over HTTP/JSON where `OTEL_EXPORTER_OTLP_ENDPOINT` is set, off otherwise; a dead collector never slows a request. Tested against a local collector in `otel.rs` and `sched.rs` and, on a GPU, in the `gpu` job (`tests/ops_check.py`).
- Ollama's API names a GGUF by its file: `/api/tags`, `/api/ps` and `/api/show` list a GGUF served as a checkpoint as its model's manifest name with its quantization (`qwen3:8b-bf16`) or its file's name (`my-model:f16`), `details.format` is `gguf`, and pull, show and delete take those names. `/api/embed` stays 501 until embeddings are served (F2b).
- `fit` sizes Kimi-K3 and DeepSeek-V4 by their experts' own bits as released (MXFP4, FP4: 4.25) apart from the rest, and reads Kimi-K3's names for its experts' width and choices a token: Kimi-K3 is 2,744.5B parameters and 1,347 GiB of experts at penguin (it said 5,462.6B and 7,632.6 GiB). The hummingbird level is not offered for Nemotron 3.5 Lightning, whose experts read its width of 2,688 (the kernels take Nemotron 3 Super's latent of 1,024): it said 11.9 GiB from a pre-packed repo that does not exist.
- The wren level (about 4.5 bits a weight) runs in the release build, for every family that lists it (Qwen3.5/3.6/3.8 dense, Nemotron-H including Nemotron 3.5 Lightning and Nemotron 3 Super's experts, Gemma 4), where before a release ran it on quantization-aware checkpoints alone (`:wren is not built yet`). Its four-bit kernels were in the release's GPU code already, so the binary and the wheels are the same size; the planner offers wren where a model fits no higher level (an 8 GB card, a 24 GB card for a 32B model), and `glyd run`'s Python handoff passes `:wren` to the engine. On a quantization-aware checkpoint wren is still exact.
- The plan that loaded is remembered by model, level and GPU and the next plan is calibrated by it: what a load took of the GPU beyond its plan (at most 1 GiB) is planned as already used, by `fit`, `run`, `serve` and `preflight` alike on the one-GPU paths; `fit` says what the model took here before. Ibis's (`qwenserve`) memory terms are the plan's constants (`plan::IBIS_*`) and its load is one `LoadPlan`, said in its log, remembered and reported as the other paths' are (`GLYD_PLAN_REPORT`).
- Windows x86_64: the release workflow builds `glyd.exe` (the engine linked in) and the GPU library DLLs of CUDA 13 and CUDA 12 (`glyd-engine-vX.Y.Z-windows-x86_64.zip` and its `.sha256`, attached to the release when the build passes). It is built on a runner with no GPU: nothing of it has run on a Windows GPU yet. GPU discovery gives up after 30 s on Windows where the driver does not answer (`GLYD_PROBE_TIMEOUT=SECONDS`, 0 waits).
- The engine runs on drivers from CUDA 12.2 (R535; Blackwell GPUs from CUDA 12.8, R570), where it needed R580. The release builds the engine's kernels twice, with CUDA 13 and with CUDA 12.9 (not compressed, which a driver below CUDA 12.4 needs), and loads the one the driver's version asks for; the engine bundle holds the CUDA 12 GPU library (not compressed) beside the CUDA 13 one, and `install.sh` and `ibis/tools/install.sh` take it. A GPU the build has no machine code for is told so ("this build has no code for <GPU>: it carries sm_80 ..."), not asked to update the driver; the release build also carries the compute_89 PTX, which a driver compiles for a GPU newer than the machine code. `GLYD_ENGINE_CUDA=12` runs the CUDA 12 kernels on a newer driver. Checked on clean rented machines with only the driver: R535 (RTX 3060), R565 (RTX 4060 Ti), R580 (RTX A4000) and R595 (RTX 3060 Ti; RTX 5060 Ti, Blackwell), benchmarks/gates/m1-2026-11-21.

- Operations: `GET /health` (up), `GET /ready` (model loaded and taking requests; 503 while loading or draining) and `GET /metrics` (Prometheus: requests by API, refusals by status, prompt and generated tokens, histograms of the first token and of the time between tokens, queue depth, sequences running, KV cache pages, GPU memory, in flight) on `glyd serve`, the lossy levels' servers and `glyd service`; SIGTERM drains (no new requests, the ones in flight finish, exit 0, or 1 at `--drain-timeout SECS`, default 30). Tested in `ops.rs`, `server.rs`, `sched.rs` and `tests/drain.rs` (the service, SIGTERM); the `gpu` job scrapes `/metrics` after real requests and drains a served model with a reply streaming (`tests/ops_check.py`).
- Secure defaults for every listener (`glyd serve`, `glyd run`, `glyd service`, `--ollama-port`): the server listens on 127.0.0.1; an address that is not this computer's own does not start without an API key unless `--insecure-no-auth` says so (the refusal comes before the model loads; the Python server's `glyd serve --host` too); the Host and Origin checks stay on for a loopback `--host`; CORS is off, with `--allowed-origins` answering exactly the pages listed (never `*`) and `--allowed-hosts` adding names; the Host check answers more container names (Docker Desktop's gateway and Kubernetes names, Lima, Minikube); a request that is slow as a whole is answered 408 (30 s for the head, 120 s for the body) and a write to a client that reads nothing gives up after 60 s; image URLs are fetched from the address that was checked, not from a second lookup (DNS rebinding). Tested in `server.rs`, `cli.rs`, `vision.rs`.
- `glyd doctor` checks the driver, CUDA, the GPUs, each backend (detected, version, accepted or rejected with the reason), the computer's memory and the memory terms a plan is made of, the disks, the model caches, the Hub and the service's and a server's ports, and says the plan `run` would load for Gemma 4 12B here; every failure has a one-line fix, and a table of failure classes (`doctor::MATRIX`) is tested against the checks. `glyd doctor --json` prints, and `--bundle [FILE]` writes, one JSON bundle (`glyd-doctor/1`) with the versions, the checks, the environment, the service's configuration and its recent logs, tokens, keys and the home folder taken out; the engine bug form asks for it.
- The plan `glyd-engine fit` prints is what `run`, `serve` and `preflight` load, for Qwen3 dense, Qwen3.5/3.6/3.8, Nemotron-H, Gemma 4 and the dynamic route (Kimi-K3, GLM-5.3-Flash, DeepSeek-V4, Muse Spark: the layers cut over the GPUs, every layer across them, Kimi's expert cache) once the model's files are here: one plan type (`plan::LoadPlan`) and one reserve (768 MiB) with each engine's measured work as its one constant, in `src/plan.rs`. `fit` sizes a model with the functions `run` does and refuses where `run` refuses, in `run`'s words; `run` says its plan before it loads. A server's users are in the plan (the Qwen3 path sized the cache for one). `fit --json` is `glyd-plan/1`. The GPU check loads a model and compares the memory it took with the plan (`GLYD_PLAN_REPORT`, `scripts/ci_plan_check.py`).
- Tool calls and reasoning per family are tested token by token (`src/families.rs`): Qwen3.8 (27B and Flash-Next, which ship one template), GLM-5.3-Flash, Kimi-K3, DeepSeek-V4 and Muse as well as Gemma 4, each from its own template's writing of a call and a reasoning, through the server's reader, reasoning split and tool parser, with the deltas a client sees (reasoning as it comes, a call's name and its arguments in pieces). The GPU job serves `google/gemma-4-12B-it` at kestrel and runs the OpenAI, Anthropic, Ollama and Open Responses client checks against it (`tests/clients`).
- Muse's ATEM calls (`<atem:function_calls>`, in a message to the tool) and its thinking (a message to `self`) are read: tool calls through OpenAI's and Anthropic's APIs, whole and streamed, and the reasoning apart from the answer (`reader::Muse`, `tools::Format::Atem`). Every family's tool call and reasoning is tested from its real chat template (`src/families.rs`: Qwen3.8, GLM-5.3-Flash, Gemma 4, Muse), and each family's call goes through both APIs in `server.rs`'s tests; the families and their formats are in docs/serve-api.md.
- Gemma 4: tool calls and thinking work. Its replies are read by a reader of their own (`reader::Gemma`, behind the `Reader` interface Kimi-K3's tags use too): the thought channel is the reasoning, a call written `<|tool_call>call:NAME{key:<|"|>text<|"|>,...}<tool_call|>` is an OpenAI tool call (arguments streamed as JSON as they come) and an Anthropic `tool_use`, and a function or a call asked for through `tool_choice` is opened in the prompt. Before, a request with tools was refused and the thought leaked into the answer.
- One command table (src/cmdtable.rs) makes `glyd --help`'s command list, `glyd help COMMAND`, `COMMAND --help`, the man page (`glyd man`; docs/glyd.1, which a test holds equal) and the refusal of `--json` or `--machine` on a command that does not take it (the refusal names those that do). `--json` is now on `ls`, `ps`, `service status`, `fit`, `doctor`, `supports`, `preflight` and `bench`; `--machine` on `fit`, `doctor` and `bench`. `glyd bench` is a command of `glyd`. `cargo install --git ... glyd --features engine` builds the one program.
- Model names from the release: `glyd names` lists them (`--json` too), `glyd names update` fetches the latest release's `models.json` (checked against the sha256 the release lists, kept only where its date is later than the program's), and a name that is not known is looked up there once a day (`GLYD_NO_REFRESH=1` stops that), so a model released after the program was built can be named. release.yml attaches `models.json` and its sha256 to each release. `deepseek` is DeepSeek-V4-Flash-0731 (the V4.1 repos are another architecture the engine does not run).
- The service holds models by GPU memory where the driver can be read (nvidia-smi): each model's footprint is measured when it loads, and a load first unloads the least recently used idle models until it fits (`--max-loaded` is a ceiling, 16, and the count, 2, where memory cannot be read); a request waits up to 30 s for a place before a 503; `glyd ps` shows each model's GPU memory. On Windows `glyd service install` makes a scheduled task of the user's, at logon, with the user's own rights; on a Mac the launchd agent was run for real (installed, answered, restarted by launchd after `kill -9`, removed).

## v0.33.1 — 2026-11-20

- The `glyd-gpu` wheels are under PyPI's 100 MB limit again (v0.33.0's were 181 MB each, and PyPI refused them, so `glyd-gpu` 0.33.0 is not on PyPI and `glyd[gpu]==0.33.0` does not install). The release GPU library is built with `GLYD_RELEASE` again, as the releases through v0.32.1 were: the default plans' kernels alone and no tuning variables, about a fifth of the size. The engine bundle's library shrinks the same way. v0.33.0's GitHub release, its `glyd` wheels and its engine bundles are as they were; use v0.33.1 for `glyd-gpu`.

## v0.33.0 — 2026-11-20

- `glyd connect [TOOL]` finds the server that runs here and prints what OpenAI and Anthropic SDKs, Claude Code, Ollama's libraries, Open WebUI (container) and Continue need to talk to it; the Host check answers `host.docker.internal` and `host.containers.internal` (Docker Desktop's and Podman's names for this computer); the client checks are in `tests/clients/` (docs/serve-api.md, Connecting tools).
- Server: Ollama's API under `/api` for the programs that talk to Ollama (Open WebUI, Continue, LangChain, the `ollama` libraries): `chat` and `generate` as JSON lines or one object (`options`, `format` with a JSON schema, `think`, tools, images, `suffix`), `tags`, `show` (with `capabilities` and `context_length`), `ps`, `version`, `pull` and `delete` for the one model a server holds; `--ollama-port N` listens on Ollama's port too where it is free. The key guards `/api`. Checked with the `ollama` Python library on Qwen3-8B.
- The engine's allow-list (`GPUS`) is per (GPU, family), and a measurement names the model it was made on and when that model was released (six months at most): the RTX 4080 SUPER is listed for the Qwen3 dense models; Gemma 4 12B, measured on it at kestrel and linnet against vLLM's 4-bit checkpoint, serves one request at a time and loses at 4 and 8 users (and by 7% to 21% on first token at one), so it is vLLM's by default there (`benchmarks/gpu/rtx4080s-gemma4-12b-2026-11-20`; docs/adding-a-gpu.md).
- Server: the Messages API (`/v1/messages`) is its own module and complete for the Anthropic SDKs and Claude Code: thinking blocks (`thinking_delta`, `signature_delta`), `stop_sequence`, `x-api-key`, Anthropic's error form, `max_tokens` required, tools Anthropic runs left out, `ping` after `message_start`; the request goes through the chat path, so its grammars and refusals apply. Checked with the `anthropic` SDK and with Claude Code 2.1 (Read and Write tools) on Qwen3-8B.
- Server: `POST /v1/responses` (OpenAI's Responses API, stateless: input items, instructions, function tools, `text.format`, every stream event), `suffix` on `/v1/completions` for fill in the middle (a model with Qwen's, StarCoder's or DeepSeek-Coder's FIM tokens), `GET /v1/models/ID`, and every error in OpenAI's form (`error.type`, `param`, `code`; 401 says `invalid_api_key`, a prompt past the context `context_length_exceeded`); a stream that asks for its usage has `usage: null` in each chunk.
- Engine: after a short prompt pass for requests that came in together, the round's decode step waits for the rest of them (first token with 4 short prompts at once 80 to 51 ms on an RTX 4080 SUPER, tokens unchanged), and the prompts of up to 8 requests that arrive together run in one pass (8 short prompts at once 162 to 65 ms on an RTX 4080 SUPER; a reply's last bits can then differ from the same prompt's alone, `GLYD_ENGINE_BATCH_PREFILL=0` keeps every reply identical to solo; `benchmarks/gpu/rtx4080s-batched-prefill-2026-11-20`).
- **Glyd is open source, all of it, under the Apache License 2.0.** The GPU library and its kernels (`gpu/`), the packer (`glyd-gpu/`),
  the Python GPU package (`glyd-gpu-py/`) and Glyd's engine (`glyd-engine/`), released compiled only from v0.27, are in this repository with
  their source, beside the codec and the store. Ibis (`ibis/`) and Starlings (`starlings/`, one model across GPUs and machines) moved in
  too. Releases v0.29.0 to v0.32.1 shipped under the Business Source License 1.1; their code is Apache-2.0 here.
- `glyd-engine fit MODEL[:LEVEL]` prints what a run would do before anything is downloaded: the level (lossless first, then the
  highest lossy level that fits, then a mixture of experts' experts in RAM), where the weights and experts go (one GPU, split, or
  experts in RAM with a GPU cache), the context, and predicted tokens/s, with every other level's fit. `--machine NAME|FILE` plans
  for another computer (presets: rtx4060-laptop, rtx4080s, rtx4090, 2x3090, l4, a6000, a100-80g, h100, 8xh100, rx7900xtx,
  m4max-64g). Predictions are checked against measured runs (src/plan.rs tests).
- The engine's five level tables and tag parsers are one module (src/levels.rs).
- Constrained decoding (llguidance): `response_format` `json_object` and `json_schema`, vLLM's `structured_outputs` and `guided_json`, `guided_regex`, `guided_choice` and `guided_grammar`, and
  forced tool calls (`tool_choice` a function or `required`) are enforced at sampling time by token masks, on every model the server runs (`glyd-engine/src/constrain.rs`); they were refused before. A constrained draw takes the GPU's 64 largest logits with the grammar's mask put on the row before the top-k (a kernel of its own, `topk64_bf16_masked`; the mask is made by worker threads beside the step and uploaded behind it) and reads the whole row only where those hold too few allowed tokens (the same draw, made on the host from the unmasked candidates, where the kernels lack it).
- `glyd run` and `glyd serve` take a GGUF: a `.gguf` file, a directory of them, or a Hub repo that holds them and no safetensors. The engine reads the file's header, metadata and
  tensors in place (src/gguf.rs; GGUF versions 2 and 3, every ggml type's size checked) and, for a Qwen3 model stored as BF16, makes the Hugging Face checkpoint it describes in the cache
  (config, tokenizer and chat template from the file's own metadata, the weights as they are) and packs that as it packs any checkpoint. F32 and F16 tensors are read where every value is
  a bf16 value exactly (llama.cpp keeps a BF16 model's norms in F32). A quantized GGUF (Q8_0, Q4_K_M, the IQ types ...) is refused, naming the types in it: its kernels are not in the engine yet.
- A GGUF in several files (`NAME-00001-of-00005.gguf`, whose first file may hold the metadata alone) is read as one model, and its files are all downloaded from a Hub repo. `glyd fit`, `supports`,
  `preflight` and `costs` take a GGUF too, a Hub repo of them by its files' headers (nothing of the weights is downloaded). A GGUF of another architecture is refused by name; of the recent families
  (Qwen3.5 to 3.8, Gemma, Muse Spark, Kimi-K3, DeepSeek-V4, GLM) it says what llama.cpp's converter did to the tensors (norm weights stored plus one, exponentials folded, experts stacked), which
  is why it is not the release's checkpoint, and the engine runs the checkpoint.
- A GGUF's tokenizer is built as the model's own tokenizer.json: byte-level BPE with any of llama.cpp's pre-tokenizers (the Qwen, Llama 3, GLM, DeepSeek, Phi and GPT-4o families' among them; src/gguf_pre.rs)
  and SentencePiece (Mistral, Gemma), whose merges come from the pieces' scores as transformers' converter makes them. Token ids and decoded text are the models' own on ten models' tokenizers
  (checked against their Hugging Face files). Another kind of tokenizer, or a pre-tokenizer the table has not, is refused by name.
- Repository: concise developer docs (`docs/architecture.md`, `ROADMAP.md`, `CONTRIBUTING.md`); codec research records moved
  under `research/codec/`, engine design notes under `glyd-engine/docs/design/`. CI split by path (`ci.yml`, `python.yml`,
  `kernels.yml`); GPU tests on a self-hosted GPU machine (`gpu.yml`) or an ephemeral cloud instance (`gpu-cloud.yml`).
- Release builds no longer rename the kernels or strip the engine's development commands: the binaries are built from this source as it
  reads.
- On Linux with an NVIDIA GPU, install.sh installs the Rust `glyd`, Glyd's engine and its GPU library in one folder: about 100 MB, no
  Python, no PyTorch. `GLYD_WITH_VLLM=1` installs the Python tool with vLLM as before (about 8 GB), for the bf16 models the engine does not
  run; a machine that already has the Python tool keeps it.
- `install.sh` takes `GLYD_RELEASE_URL` (a mirror, or `file:///DIR`) in place of the GitHub release's download URL, for the compression program's and the engine's tarballs.
- Every artifact of a release is built from this repository: `release.yml` (the CLI tarballs and wheels) and `release-gpu.yml` (the GPU libraries, the engine, the `glyd-gpu` wheels and the `glyd-engine-vX.Y.Z-linux-{x86_64,aarch64}.tar.gz` bundles with their `.sha256`).
- `glyd run` and `glyd serve` run DeepSeek-V4-Flash, GLM-5.3-Flash, Muse Spark and Nemotron 3.5 Lightning on Glyd's engine at penguin:
  the release's weights exactly (an FP8 or FP4 release as it is, a bf16 one lossless). The layers are split over the machine's GPUs by
  their free memory (`--split CUTS --devices GPUS` chooses); where the GPUs do not hold the model, `run` says how much it needs and stops.
  `glyd preflight` and `glyd fetch` know these models too.
- `glyd run` and `glyd serve` run Kimi-K3 (2.8T parameters, MXFP4 experts) at penguin, the release's weights exactly. Where the GPUs
  don't hold its 1.45 TB of experts, they stay in the computer's memory and each GPU keeps as many as fit, the ones the router asks for
  (8x A100 80 GB: 318 to 430 of a layer's 896). `run` says how many, and refuses with the numbers where the memory is short. On 8x A100
  80 GB: ready in 35 minutes, about 4 tokens a second. The experts the GPUs don't hold are computed on the host's cores beside the copies
  of the others. On A100, H100 and B200 its bf16 matrices are held in Glyd's 12-bit lossless layout, the faster one there (one H100: 22% a
  step). `--context` takes any length the memory holds. Its reasoning comes back apart, and its tool calls as OpenAI tool calls,
  `tool_choice` `required` or a named function too.
- Downloads add connections while that makes them faster (8 to start, up to 64): a datacenter link gives a connection a few MB/s.
- Models with FP4 experts load faster: the packs are checked code by code, with no matrix of values made.
- An FP8 release whose weights do not fit the GPUs as they are is held in Glyd's lossless FP8 coding (the same values, about 7 bits in 8):
  GLM-5.3-Flash fits four 80 GB GPUs.
- `glyd serve` of DeepSeek-V4-Flash and GLM-5.3-Flash takes `tools`: the model's tool calls come back as OpenAI tool calls, whole or
  streamed, with `tool_choice` `required` or a named function.
- Nemotron 3 Super at hummingbird runs on the same engine as the other models, its expert cache in the computer's memory included, with
  the same outputs.
- `glyd-engine costs MODEL[:level]` prints the model's cost profile at the level from its packed files: each layer's resident bytes by component, the bytes a
  decoded token reads, the KV and state bytes per token, with `--predict` the decode speed over this machine's memory tiers (`glyd-engine rates` measures them).
  `glyd serve` gives the same as `costs` in `/v1/glyd/info`, with the allocation measured; `glyd-engine preflight MODEL:level --costs` prints it where `glyd run` asks. docs/cost-profile.md.
- `glyd run google/gemma-4-12B-it` (or `google/gemma-4-31B-it`, or their penguin repos) on a GPU without room for penguin names the wren repo and the memory
  it takes, where it fits (`glyd run glyd/gemma-4-12B-wren fits: ...`), and stops there; it handed the model to vLLM, whose bf16 needs more memory still, and
  which printed a second estimate and suggested a model Glyd does not run.
- One program: `glyd` with the engine linked (the `engine` feature of the root crate, which the engine bundle of a release is built with). `glyd run`, `serve`, `pull`, `fit`, `doctor`,
  `login`, `fetch`, `supports`, `preflight`, `prepare`, `costs`, `rates` and `rangeworker` are its own, with no `glyd-engine` on PATH; `glyd-engine` stays, as a link to `glyd` (or a copy named so), which
  takes the engine's old command line, and as the cargo package. `fit` and `pull` reach the engine where they used to print "Unknown option"; with no engine here the answer says so. `glyd` with no words
  explains the models first and the exit status (0 done, 1 an error, 3 not supported). install.sh puts the one program in place of the compression program and links `glyd-engine` to it.
- Model names: `glyd run gemma4`, `glyd pull qwen3.8:27b:linnet`, `glyd fit gemma4:31b`. A name is `NAME[:SIZE][:LEVEL]` from a versioned manifest (`glyd-engine/models.json`, in the program; `$GLYD_MODELS` or `<cache>/models.json` names another),
  a tag of letters only is a level and `:27b` a size, a name with no size is the family's default (Gemma 4 12B, Qwen3.8-27B, GLM-5.3-Flash, Kimi-K3, Muse-Spark-Open: released within six months), the older families (Qwen3, Qwen3.5, Qwen3.6, Nemotron 3) still resolve but are no default or example, and a name that is none says the names and the nearest one. A Hub id, a directory and a GGUF file are taken as before.
  `glyd pull` downloads a model (the level's pre-packed repo where there is one, else the release's own weights, which the first run packs); `glyd ls [--all] [--json]` lists what the Hub's cache holds with its level and size
  on disk and the packed copies made for this GPU; `glyd rm NAME|ORG/NAME[:LEVEL]` takes a model out of the cache and its packed copies, and no other model's.
- The background service (docs/service.md): `glyd service` owns the API port (127.0.0.1:11434, fixed: a port in use is an error that names the program), loads a model when a request names it, unloads it after
  `--keep-alive` idle (5 minutes) and holds `--max-loaded` models (2; the least recently used idle one makes room, and a load that fails is tried again with the idle ones unloaded). Each model is a `glyd serve` of its own,
  so the server's behaviour is unchanged. `glyd ps` shows what is loaded, `glyd stop MODEL|--all` unloads, `glyd run MODEL` chats through the service where it runs, and `glyd service install` makes it a user unit
  (systemd, launchd; install.sh does it on Linux with an NVIDIA GPU, `GLYD_NO_SERVICE=1` leaves it out). It loads only downloaded models, refuses a foreign Host or Origin, and its stop and unload need a secret only the account can read.

## v0.32.1 — 2026-10-17

- `glyd fetch MODEL` downloads a model (or `MODEL:LEVEL`'s pre-packed repo) without running it; the pip-installed `glyd` sent it to
  the compression program. `glyd fetch glyd/gemma-4-12B-wren` asked the Hub for `glyd/gemma-4-12B-wren-wren`; a repo's own name is now
  fetched as it is.
- `glyd verify glyd/gemma-4-12B-penguin` downloads the repo first when it is not on this computer (it said to download it with `hf download`).
- `glyd run` of a Gemma 4 or lossy-level `glyd/` repo on a GPU without room for it says so and stops; it handed the repo to vLLM, which
  cannot read those files, and printed a second, different estimate.
- Gemma 4 writes faster on Glyd's engine (wren and drafting; the step's attention, and the products of a step and of a drafts' check read
  closer to the card's memory speed). RTX 4080 SUPER, Gemma 4 12B at wren, one user, without the draft model: 81.2 to 88.9 tokens a second
  in chat, 74.7 to 82.1 after a 4K-token prompt, 59.5 to 64.0 after a 30K-token prompt. Outputs are the same, with and without drafting.

## v0.32.0 — 2026-10-17

- Gemma 4 12B and 31B at penguin, lossless: `glyd run glyd/gemma-4-12B-penguin` downloads `glyd/gemma-4-12B-penguin` (16.1 GB, plus
  Google's 0.88 GB draft model); the 31B is `glyd/gemma-4-31B-penguin` (41.3 GB + 0.97 GB). Every weight is Google's bf16 weight, bit for
  bit (`glyd verify` checks it), at about 10.8 bits per weight: the 12B takes 15.0 GiB on the GPU in place of 22.2 GiB and runs on a 24 GB
  card, the 31B 38.4 GiB in place of 57.2 GiB and runs on a 48 GB card. Measured, one user, greedy, with the draft model (without it):
  - RTX 4090, 12B: 89.8 tokens a second in chat (50.8); a 28K-token prompt read in 7.6 s.
  - RTX A6000 48 GB, 31B: 34.3 in chat (13.3); a 24K-token prompt read in 35.5 s. H100 PCIe, 31B: 61.8 (30.0); 23.0 s.
  - GSM8K 72/75 and MMLU-Pro 67/75, both sizes. KLD against transformers' float32 run (wikitext-2, 32 x 512), 12B: 0.170, where
    transformers' own bf16 runs are at 0.132 and 0.143.
- `glyd run google/gemma-4-12B-it` (and 31B), with no level, runs lossless (penguin) on Glyd's engine where the GPU has room: the engine's
  check before the download now takes Gemma 4 the way `run` and `serve` do (it said "runs Qwen3 models so far" and handed the model to vLLM).
  12B takes about 17.5 GiB at 4096 tokens of context with its draft model, 31B about 42.1 GiB.
- `glyd serve`: a request that fails has its reason in the server's log, not only in the reply to the client.

## v0.31.1 — 2026-10-16

- `glyd run google/gemma-4-31B-it:wren` (and `google/gemma-4-12B-it:wren`) runs the wren repo on Glyd's engine; 0.31.0 refused it
  (":wren is not built yet"). `glyd run glyd/gemma-4-31B-wren` works as before.
- `glyd serve` runs Gemma 4 on Glyd's engine. 0.31.0 handed it to vLLM, which has no route for these files.
- Downloads from Hugging Face go on over IPv4 when a request over IPv6 fails or is reset, and stay on IPv4 for the run;
  `GLYD_IPV4=1` uses IPv4 from the start.
- `/health` answers 503 (`{"status":"loading"}`) while the Qwen3.8-Flash-Next server is still loading its model, and 200 once it can serve.
- `glyd run`, `serve`, `pack` and `verify` on a computer other than Linux say they run on Linux with an NVIDIA GPU, instead of
  suggesting `pip install "glyd[gpu]"`, which finds no glyd-gpu build there.

## v0.31.0 — 2026-10-15

- Gemma 4 31B and 12B at `:wren`: `glyd run glyd/gemma-4-31B-wren` downloads
  `glyd/gemma-4-31B-wren` (17.4 GB + its 1.0 GB draft model); 12B is `glyd/gemma-4-12B-wren` (6.8 GB + 0.85 GB). Packed from Google's QAT
  checkpoints, which are 4-bit codes times a scale per 32 weights: wren keeps them bit for bit (4.5 bits a weight; the pack refuses a matrix
  it cannot give back exactly). Release builds now run wren on a QAT checkpoint; wren on other checkpoints stays a development build's.
- Drafting with Google's Gemma 4 draft models (the `-assistant` repos, shipped in each repo's draft/): the draft model proposes up to 8
  tokens a round and the model checks them in one pass; greedy output is the same token for token, sampled output keeps the model's
  distribution. `--no-draft` runs without it. Measured, one user, greedy: RTX 4090, 31B: 46 tokens a second plain, 78 with the draft model
  on chat prompts (up to 176 on predictable text), a 30K-token prompt read in 20 s; RTX 4080 SUPER, 12B: 82.5 plain, 109 served on chat
  prompts (232 on the engine test), 30K-token prompt 12.9 s. GSM8K 72/75 (both), MMLU-Pro 70/75 (31B), 66/75 (12B); KLD 0.018 against
  Google's QAT weights in transformers (31B, wikitext-2 32 x 512).
- Long prompts on Gemma 4 run on tensor cores (attention for both the 256- and the 512-wide heads): 31B's 30K-token prompt 34 s → 20 s.
- `glyd verify MODEL`: decodes every packed tensor on the CPU and checks every tensor against the sha256 recorded when it was packed; says
  whether the level holds the source's weights bit for bit (penguin; wren of a QAT checkpoint). glyd/gemma-4-12B-wren: 7 s on 16 cores.

## v0.30.0 — 2026-10-10

- Download and run: `glyd run MODEL:linnet` (or `:kestrel`) downloads the pre-packed checkpoint `glyd/NAME-LEVEL` from Hugging Face where
  one exists and starts from it; other models are packed once into the cache (glyd-engine/src/cli.rs `pre_packed`, store.rs). Published:
  Qwen3.8-27B, Qwen3.6-27B and Qwen3.5-27B/9B/4B/2B/0.8B at kestrel and linnet, each card with its measured size, speed (RTX 4090, RTX A6000,
  L40S; a 16 GB card for the 9B) and KL against bf16; the 9B and Qwen3.8-27B cards also GSM8K beside bf16 (Inspect AI through `glyd serve`;
  `.eval_results/glyd.yaml`).
- Nemotron 3 Super at `:hummingbird` (release builds now run Nemotron-H models): the routed experts as codebook neuron rows at 3 and 2 bits
  (2.99 bits a weight, from a calibration), every other matrix six-bit, 48.7 GB as `glyd/nemotron-3-hummingbird`. Where the GPU cannot hold
  it, an expert cache keeps the most-asked-for experts on the GPU and the rest in the computer's memory, and the CPU computes the experts that
  are not on the GPU from where they are held (src/offload.rs, src/cpu_hb.rs); where the computer's memory cannot hold them either, the rest
  stay in the packed directory and are read as needed (`--host-memory GIB`, default what the computer has free; src/disk.rs). Measured
  (decode, one user, 255 greedy tokens): RTX 4090 43.6 tokens a second; a 16 GB card's budget 35.4; RTX 3090 37.0; with 20 GiB of RAM for the
  experts (a 32 GB PC) 17.7 and 13.1; llama.cpp with Unsloth's UD-Q2_K_XL (54.7 GB) on the same RTX 4090: 17.4. GSM8K 97.0% (300 questions),
  MMLU-Pro 76.6% (222), non-thinking (benchmarks/gpu/nh-hb-*-2026-10-10, benchmarks/cards/2026-10-10).
- Tool calls in the XML format (Qwen3.5, 3.6, 3.8 and Nemotron 3's templates; vLLM's qwen3_coder parser) come back as `tool_calls`, whole and
  streamed, with `tool_choice` (src/tools.rs). Before, `glyd serve MODEL:linnet` returned them as plain text.
- Sampled decode on the engine's levels: the 64 largest logits are found on the GPU and the draw is made from them (penalties, top-k, top-p),
  in place of copying every logit to the host at each step (its speed on a GPU is still to be measured).
- Levels: Glyd's levels are penguin, kestrel, linnet, wren and hummingbird; a release build runs penguin, kestrel, linnet and hummingbird (wren
  is a development build's), and `:sparrow` is no level.

## v0.29.4 — 2026-10-09

- Levels: `glyd run MODEL:LEVEL` (glyd-engine/src/cli.rs `level()`, glyd_gpu/engine.py `level_of`). `:penguin` lossless (default);
  `:kestrel` = Int6 (v0.29.3's `--lossy`, still accepted); `:linnet` = Int5, new: five-bit block codes, runs of 32 of a row, one bf16
  scale, 5.53 bits per weight (gpu/glyd_gpu.cu `Int5`, glyd-gpu `pack_int5`/`unpack_int5`, `--layout i5`). Kestrel and linnet run on the
  engine only; sparrow, wren and hummingbird are refused as not built. Qwen/Qwen3.8-27B, 1,024 + 256 tokens, one user, A100-SXM4-80GB:
  linnet 17.351 GiB, 47.53 tok/s, 19.50 GiB in use; kestrel 20.479 GiB, 46.34 tok/s (benchmarks/gpu/0294-check-2026-10-09).
- Best-fit scales for Int6 and Int5: the first of 16 scales (0.70 to 1.0 of the run's largest magnitude over the code range) with the
  least squared error, pruned exactly. KL vs bf16 on 253,952 WikiText-2 positions: kestrel 0.00477 (v0.29.3: 0.00513; FP8 0.00465),
  linnet 0.01393 (benchmarks/gpu/int5-a100-2026-10-09). Packing at load is slower: A100 127 s (kestrel) and 157 s (linnet), against 49 s
  and 51 s with the single scale; pre-packed checkpoints (0.30.0) remove it.
- READMEs and help: the levels.

## v0.29.3 — 2026-10-09

- `glyd run MODEL --lossy` stores each run of 32 weights of a row as six-bit codes with one bf16 scale: about 6.5 bits per weight (6.8 in
  v0.29.2), still not lossless, and closer to bf16. With Qwen/Qwen3.8-27B, the next token's distribution differs from bf16's by a KL
  divergence of 0.00513 on 253,952 positions of WikiText-2, against 0.00831 for v0.29.2's weights and 0.00465 for Qwen/Qwen3.8-27B-FP8
  ([benchmarks/gpu/int6-l40-2026-10-09](benchmarks/gpu/int6-l40-2026-10-09/README.md)). It is faster too, and a decode step's small
  products in these models now spread over the whole GPU. Qwen/Qwen3.8-27B, a prompt of 1,024 tokens and 256 more, one user:
  - one L40: 31.3 tokens a second (v0.29.2: 25.8) with 20.5 GiB of weights, first token 481 ms; vLLM 0.30.0 with the FP8 checkpoint
    25.4 tokens a second with 28.0 GiB, first token 504 ms (measured on another L40).
  - one A100 80GB: 45.0 tokens a second (v0.29.2: 18.5), first token 438 ms; vLLM 0.30.0 with the FP8 checkpoint 47.5 tokens a second,
    first token 380 ms, on the same GPU.
  - Loading packs the weights faster: 52 s on the L40 (v0.29.2: 78 s).

## v0.29.2 — 2026-10-08

- `glyd run MODEL --lossy`: Qwen3.5, Qwen3.6 and Qwen3.8 dense models on Glyd's own engine with every weight rounded (about 6.8 bits per
  weight; not lossless), one user at a time, in the terminal (one answer with `--prompt`, or a chat). It downloads the model's bf16
  checkpoint and packs it as it loads. vLLM has no such path: where the engine does not run the model (the GPU, its memory, the driver),
  `--lossy` says why and stops, and nothing runs on vLLM. Measured on one L40 with Qwen/Qwen3.8-27B, a prompt of 1,024 tokens and 256 more:
  21.2 GiB of weights and 25.8 tokens a second, against 28.0 GiB and 25.4 tokens a second for vLLM 0.30.0 with Qwen/Qwen3.8-27B-FP8
  (first token 526 ms against 504 ms); started in 67 s with the checkpoint on disk; 32,768 tokens of context. The same values scored a
  78.68% mean on 13,243 questions of six suites against 78.54% for bf16 and 78.55% for the FP8 checkpoint, a statistically inconclusive
  difference ([benchmarks/weights/candidate-a7-quality-2026-10-08](benchmarks/weights/candidate-a7-quality-2026-10-08/README.md)).
- glyd_gpu loads and saves these weights (`glyd-v6` checkpoints; `glyd-gpu pack --layout a`).

## v0.29.1 — 2026-10-06

- Mixtures of experts whose experts clamp their activation (GLM-5.3-Flash-BF16, Hy4-preview, K-EXAONE-2.0, Ling-3.0-flash): v0.29.0 ran those
  experts without the clamp under `--quantization glyd` (and so under `glyd run` and `glyd serve`), so their outputs could differ from bf16's.
  They now give bf16's result: those layers' experts stay bf16, and `exact` mode is bf16's bit for bit as before.
- `glyd run` and `glyd serve` on 2026 models that v0.29.0 did not start or answered wrongly:
  - Gemma 4 starts (v0.29.0 stopped with `AmbiguousGlobalPerLayerAttributeError` under transformers 5.18).
  - NVIDIA-Nemotron-3-Nano-4B-BF16 is no longer refused (v0.29.0 put its weights at 33.6 GiB).
  - vLLM's tool-call and reasoning parsers for every 2026 family: Qwen3.5, 3.6 and 3.8, Qwen3-Coder-Next, Gemma 4, Nemotron 3 and 3.5,
    GLM-5.x and GLM-4.7-Flash, MiniMax M2.x and M3, Kimi K2.x and K3, DeepSeek V4 and V4.1, MiMo V2, Ling 3, EXAONE 4.5, LFM2.5, Granite 4.1
    and 4.2, MiniCPM5, Apertus, Muse-Glimmer, Inkling, Jamba2, Mellum2, Command A+, Hy3 and Hy4, Step 3.5 and 3.7. v0.29.0 gave Qwen3.5 and
    Gemma 4 none on the Hub's configs, and MiniCPM5's tool calls failed with HTTP 400.
  - The context is sized from each layer of the model (full and sliding-window attention, linear attention, Mamba, experts), so it fits
    vLLM on the first start: v0.29.0 asked vLLM for more than it held on Qwen3.5-9B and restarted it.
  - Where a model does not fit, the smaller one `glyd run` suggests is from the model's own family for Gemma 4, Granite 4.2, LFM2.5,
    Nemotron and MiniCPM5.
  - Measured on an RTX 4090 with vLLM 0.30.0, `glyd run --prompt` and `glyd serve` with a tool call, the turn after it, the thinking
    apart from the answer and a prompt of about 90% of the context, every check passed: Qwen3.5-9B (context 183,296 tokens),
    gemma-4-12B-it (124,928), MiniCPM5-2B (131,072), NVIDIA-Nemotron-3-Nano-4B-BF16 (262,144).
- Less memory on 2026 models: `--quantization glyd` also packs the embeddings and other layers that v0.29.0 left bf16 on these
  models (Qwen3.5, 3.6 and 3.8, Nemotron 3, LFM2.5, Jamba2, Olmo-Hybrid, Ling and others). Measured on an RTX
  4090 with vLLM 0.30.0: Qwen3.5-9B's weights take 12.01 GiB against 12.69 with glyd-gpu 0.29.0, at the same speed (one user 74.1 tokens a
  second against 73.9, 32 users 954.9 against 954.9; 1,024 tokens in, 256 out). Against bf16 in the same run (Qwen3.5-9B's language model alone,
  as bf16 does not fit the card with vLLM's defaults): 11.38 against 16.80 GiB; Qwen3.5-0.8B 1.23 against 1.72, LFM2.5-350M 0.48 against
  0.69, NVIDIA-Nemotron-3-Nano-4B-BF16 5.40 against 7.47, AI21-Jamba2-3B 4.71 against 5.68. Every packed weight reads back bit for bit and
  `exact` mode gives bf16's tokens and log-probabilities bit for bit on all five.
- `python -m glyd_gpu pack MODEL OUT --tables` (and `glyd.save_pretrained(model, path, tables=True)`) also packs a model's embeddings and its other large tables
  in the save, for a smaller save; it loads to the same weights, bit for bit, and the same GPU memory. Such a save is format glyd-v5:
  glyd 0.29.0 and before do not load it, and vLLM does not serve it yet. Saves made without `--tables` are unchanged (glyd-v4, glyd-v3 with
  `--layout mma12`). `glyd verify` reads glyd-v5.

## v0.29.0 — 2026-10-06

- Glyd's own engine, `glyd-engine`, ships in the `glyd-gpu` wheels beside the library (Linux, x86_64 and aarch64): a program of its own (Rust; the CUDA driver and Glyd's GPU library are all it
  opens) that runs Qwen3 models in the terminal, at a page and as an OpenAI-compatible API. `glyd run` hands a Qwen3 model to it only on a GPU where it is measured at least as fast as vLLM and with less memory,
  and only where it will certainly run the model: before anything is downloaded it checks the GPU a run would use (the one with the most free memory), its driver, the model, the memory and the disks. No GPU
  meets that yet, so by default every model runs on vLLM, as in v0.28; the first line a command prints says which one runs the model, and why where it is vLLM. `glyd serve` runs vLLM, which serves more
  users at once than the engine's 8. `GLYD_ENGINE=1` runs the engine on any GPU it runs on (its checks of the GPU, the driver, the model and the memory still apply), `GLYD_ENGINE=0` keeps vLLM for any model, and `glyd-engine run` and `glyd-engine serve` run the engine
  directly. Where the engine does not get up (it refuses the model, runs out of memory, crashes, is killed, or shows no sign of life for 15 minutes) the same command goes on with vLLM; once it is up, a crash is
  reported and the model is not started again. The engine downloads and packs the model on its first run, chooses the context from the GPU's
  memory (8,192 tokens where it has room), and decodes up to 4 users' replies together by default (`--users N`, 1 to 8, as far as the memory allows).
  - Its API takes tool calls (`tools` with `tool_choice` auto, none, a named function or required, and `parallel_tool_calls`; the model's `<tool_call>` blocks as `tool_calls`, whole and streamed, so Open WebUI's
    chats, which carry `tools`, are answered; the arguments of a forced call are the model's, not checked against the tool's schema), `logprobs` and `top_logprobs` up to 20 (the model's own log-probabilities, as
    vLLM's default gives them) and a plain completion's `logprobs`, `n` up to 8 (each choice has its own seed, index and finish reason), `logit_bias`, `stop_token_ids`, `min_tokens`, `allowed_token_ids`,
    `include_stop_str_in_output`, `skip_special_tokens`, `echo`, prompts as token ids or as a list, and the ranges and messages of vLLM's own checks. A request for a JSON object or a JSON schema
    (`response_format`), `guided_*`, `structured_outputs` or another field only vLLM does is refused with a 400 that says so (`GLYD_ENGINE=0` runs vLLM, which takes it). On this computer's own address the server
    makes the Host (421) and Origin (403) checks of the vLLM-based server, a request's header block is bounded (431 past 64 KiB or 256 headers), and `--hf-token` is read.
- `glyd run` and `glyd serve` start vLLM compiled (torch.compile and CUDA graphs, vLLM's own default) wherever the chat keeps
  8,192 tokens of context, and eager only where that gives a longer chat; v0.28 always started it eager. One user's reply of 256
  tokens to a prompt of about 1,000, the median of three, vLLM 0.30.0: Qwen3.5-9B 115.9 tokens a second against 28.7 eager (v0.28's
  mode) on an RTX 5090, 77.3 against 26.6 on an RTX 4090. A first start compiles: Qwen3.5-9B was up in 135 s on the RTX 5090 (72 s eager).
- Qwen3.5 (2026), measured with Qwen3.5-9B and vLLM 0.30.0: the weights take 12.68 GiB on an RTX 4090 (the tiered layout) and
  13.89 GiB on an RTX 5090 (the 12-bit layout) against bf16's 17.66 GiB. On the RTX 4090 (24 GB) bf16 did not start with vLLM's
  default settings (out of memory at a 4,096-token context); `glyd run` runs it there with a 189,440-token context.
- The license: from v0.29.0 all of Glyd is under the Business Source License 1.1 (`LICENSE`): the `glyd` crate and
  command line, the C ABI, the Python and Go bindings, the store and the GPU package `glyd-gpu`. Free forever for
  personal and non-commercial use (including education, research and nonprofits) on computers you own or rent for
  yourself, and for anyone to try, test and develop with; commercial use needs a license (suryakoritala@getglyd.com);
  each version becomes Apache-2.0 four years after its release.
  - Releases up to v0.28 keep the licenses they shipped with: the codec (the `glyd` crate, the command line, the C ABI
    and the bindings) BSD-3-Clause OR GPL-2.0-only, the store and the GPU package BUSL-1.1 on the terms of their own
    LICENSE files. Their tags, wheels and crates are unchanged.
  - `LICENSE` is the one license file: `COPYING` (the GPL's text) and `glyd-store/LICENSE` are gone, and the release
    tarballs, the wheels and the crates carry `LICENSE` alone. Code in `third_party/` keeps its own license.

## v0.28.0 — 2026-10-04

- The whole model smaller under vLLM: `vllm serve --quantization glyd`, and so `glyd run` and `glyd serve`, packs the
  embedding and the output layer (the LM head) as it packs the Linears, so the whole model's weights are about a third
  under bf16's, not only its large matrices, and the memory this frees becomes KV cache. Every row of the embedding
  reads back bit for bit; the output layer's product is within the same tolerance as every other product; a model
  whose config ties the two has one packed copy. `exact` is unchanged: vLLM's bf16 logits bit for bit (it keeps the
  output layer as vLLM runs it).
  - On an L4, v0.27.0 from PyPI against v0.28.0, the same vLLM 0.30.0 in its default mode (compiled, CUDA graphs),
    alternated in one session. The weights and the KV cache as vLLM's log gives them with its own KV cache
    (`--max-model-len 4096`, 90% of the GPU's memory), the cache of a later start with a first start's, on an empty
    compile cache, in brackets:
    - Qwen3-8B: weights 15.27 GiB in bf16, 11.38 with v0.27.0 (25.5% under bf16's) and **10.38 (32.0% under)**; KV cache
      27,024 tokens in bf16, 54,464 (38,912) with v0.27.0 and **60,736 (60,736)**.
    - Llama-3.1-8B: weights 15.0 GiB in bf16, 11.05 with v0.27.0 (26.3% under bf16's) and **10.16 (32.3% under)**; KV
      cache 32,592 tokens in bf16, 64,368 (50,032) with v0.27.0 and **70,112 (70,112)**.
    - Qwen3-4B (the config ties the embedding and the output layer: one packed copy): weights 7.56 GiB in bf16, 5.48
      with v0.27.0 (27.5% under bf16's) and **5.16 (31.7% under)**; KV cache 83,408 tokens in bf16, 97,488 (88,048) with
      v0.27.0 and **99,312 (99,120)**.
  - A first start (on an empty compile cache) no longer logs a much smaller KV cache than a later one. For Qwen3-8B,
    Llama-3.1-8B, Qwen3-4B, v0.27.0's first start held 38,912 against 54,464; 50,032 against 64,368; 88,048 against
    97,488 tokens on a later start; v0.28.0's held 60,736 on both; 70,112 on both; 99,120 against 99,312 (bf16's own,
    Qwen3-8B: 19,760 against 27,024).
  - One user's tokens a second (one request, 1,024 tokens in and 256 out, vLLM's own KV cache, the median of three
    rounds, alternated): Qwen3-8B 22.54 against 21.16 (**1.065x**; rounds 1.059, 1.064, 1.065); Llama-3.1-8B 23.01
    against 21.92 (**1.050x**; rounds 1.050, 1.050, 1.054); Qwen3-4B 39.62 against 37.54 (**1.055x**; rounds 1.053,
    1.055, 1.054).
  - `vllm bench serve`, 1,024 tokens in and 256 out, the same flags but the KV cache at its default (`auto`: lossless on
    an L4), saturated (256 requests at once), two rounds with prompts of their own a pass (the prefix cache's hit rate
    in the servers' logs at most 0.4%): Qwen3-8B 1.33 and 1.31 requests a second against 1.21 and 1.20 (**1.095x** and
    **1.095x**), the first token after 81,904 and 83,147 ms against 87,470 and 88,085, each token 176.9 and 178.4 ms
    against 171.6 and 173.0, the KV cache 79,600 tokens against 71,248 (a first start of v0.27.0's: 50,608);
    Llama-3.1-8B 1.37 and 1.36 requests a second against 1.32 and 1.31 (**1.040x** and **1.041x**), the first token
    after 75,873 and 76,185 ms against 81,325 and 81,793, each token 187.6 and 188.3 ms against 181.0 and 181.8, the KV
    cache 90,384 tokens against 81,792 (a first start of v0.27.0's: 62,784); Qwen3-4B 2.33 and 2.33 requests a second
    against 2.26 and 2.25 (**1.031x** and **1.037x**), the first token after 40,851 and 40,708 ms against 42,008 and
    42,143, each token 151.2 and 150.7 ms against 153.9 and 154.3, the KV cache 129,344 tokens against 127,152 (a first
    start of v0.27.0's: 114,656).
    - At 1 request a second (64 requests, the same flags): Qwen3-8B 0.83 and 0.82 requests a second against 0.82 and
      0.81, the first token 633 and 593 ms against 659 and 608, each token 83.8 and 85.3 ms against 88.4 and 91.0;
      Llama-3.1-8B 0.83 and 0.83 requests a second against 0.83 and 0.82, the first token 638 and 588 ms against 639 and
      601, each token 79.8 and 82.1 ms against 83.6 and 86.0; Qwen3-4B 0.90 and 0.89 requests a second against 0.89 and
      0.89, the first token 298 and 291 ms against 300 and 295, each token 38.1 and 38.5 ms against 38.8 and 39.6.
  - They stay as vLLM runs them, with a line in the log that says why, under a `fraction` below 1, speculative
    decoding, `exact` (the output layer alone: an untied model's embedding is packed, a tied model's one table stays),
    an output layer whose dtype is not bf16, an embedding class that is not a plain lookup, and a hidden size that is
    not a multiple of 64. The lossless KV cache works with them. `glyd run` and `glyd doctor` count the packed tables
    when they work out what fits the GPU.
  - Tensor parallel 2 was checked on two L4s (of an AWS g6.12xlarge): Qwen3-4B (7 of 7 checks) and two tiny models, one
    tied and one untied (8 of 8): each rank packs its share of the tables, every lookup is the checkpoint's row bit for
    bit, and `exact` is bf16 eager's bit for bit. That run was on the code as of 2026-10-04, before the release's last
    merges.
  Logs: [benchmarks/gpu/vllm-v028-l4-2026-10-04](benchmarks/gpu/vllm-v028-l4-2026-10-04), [vllm-full33-l4-2026-10-03](benchmarks/gpu/vllm-full33-l4-2026-10-03),
  [l4x2-vllm-tp2-2026-10-04](benchmarks/gpu/l4x2-vllm-tp2-2026-10-04).
- Mixtures of experts serve faster than bf16. Against vLLM's own bf16 path with its default MoE settings (its log says
  `Using default MoE config. Performance might be sub-optimal!`, and a tuned bf16 would be faster than that baseline:
  not measured), 1,024 tokens in and 256 out, saturated, vLLM 0.30.0:
  - On an H100 SXM, Qwen3-30B-A3B: 13.13 requests a second against 12.32 (**1.07x**), and 17.10 with the lossless KV
    cache (**1.39x**); the first token after 3,853 ms and 3,437 ms against 6,920 (0.56x and 0.50x), each token 45.9 and
    43.7 ms against 27.2 (1.69x and 1.61x as long). The weights take 44.65 GiB against 56.88, and the KV cache holds
    251,696 and 331,008 tokens against 118,720. At 1 request a second: 0.98 and 0.97 requests a second against 0.97,
    each token 6.3 ms against 6.6.
  - On an A100 40 GB, Qwen3-16B-A3B (Qwen3-30B-A3B with half its experts; the 30B does not fit in bf16): 6.18 requests
    a second with the lossless KV cache against 4.12 (**1.50x**), the first token after 14,233 ms against 27,100
    (0.53x), each token 62.9 ms against 30.9 (2.04x as long). The weights take 23.97 GiB against 29.87, and the KV cache
    holds 144,896 tokens against 40,288 (3.60x). At 1 request a second: 0.95 against 0.94 requests a second, each
    token 12.3 ms against 13.9 (0.88x), and the first token 110 ms against 102 (1.08x later).
  - Prompt steps are where Glyd is behind: in the H100 run 5.7 s of the saturated pass's 14.3 s with the KV cache were
    32 prompt steps, 22 us a prompt token against bf16's 15, while its 255 decode steps took 8.6 s against bf16's 15.7.
    The attention products and the router stay bf16 for a mixture of experts' model on an H100 and an A100.
  - Both runs are of the mixture-of-experts work as it stood on 2026-10-03, with no setting changed by hand; they were
    not repeated on the release's final tree.
  Logs: [benchmarks/gpu/h100-moe-v028-2026-10-03](benchmarks/gpu/h100-moe-v028-2026-10-03),
  [a100-moe-v028-2026-10-03](benchmarks/gpu/a100-moe-v028-2026-10-03).
- A newer model under vLLM: Qwen3.8-27B (text only), on an H100 80GB HBM3, vLLM 0.30.0, 1,024 tokens in and 256 out. The
  weights take 38.77 GiB against bf16's 50.22 (22.8% under, the `mma12` layout this GPU takes by default; v0.27.0:
  39.69), and the KV cache holds 204,117 tokens against 122,538 (1.67x; bf16 started again at the end: 132,778).
  Saturated (256 requests at once): 5.05 requests a second against 4.72 and 4.70 (**1.07x**), the first token 0.84x
  as late, each token 1.43x as long. At 1 request a second: 0.92 against 0.92, each token 21.7 ms against 23.4 (0.92x),
  the first token 227 ms against 199. bf16's continuations scored on Glyd: top-1 99.22% (bf16 against itself started
  again: 99.22%). The lossless KV cache stays off for this model, with a line in the log that says why (linear
  attention and head size 256 are not held yet). Glyd's saturated passes drew more power and ran at a lower clock
  (1,852 MHz against 1,980), so the run's own clock check marks it not comparable. Logs: [benchmarks/gpu/h100-qwen38-v028-2026-10-03](benchmarks/gpu/h100-qwen38-v028-2026-10-03).
- The smallest layout (`mma`) is faster at 1 to 16 tokens a step. On an L4, which takes it by default, one user's tokens
  a second on Qwen3-8B with the embedding and the output layer left as vLLM runs them are **1.042x** v0.27.0's (22.07
  against 21.19; rounds 1.041, 1.043, 1.036), and 1.065x with them packed too (above). The GPUs that take the `mma12`
  layout by default (the A10, A100, H100 and GH200) are unchanged. Logs:
  [benchmarks/gpu/vllm-v028-l4-2026-10-04](benchmarks/gpu/vllm-v028-l4-2026-10-04) (`one_user/Qwen3-8B/layout_alone`).
- Saves are format glyd-v4: `glyd pack` and `save_pretrained` write the smallest layout as glyd-v4 (`--layout mma12`
  stays glyd-v3). Every earlier save loads (a glyd-v1 or glyd-v2 save is packed again as it loads); glyd-v4 saves are
  refused, by their format, by v0.27.0 and earlier. The C API is version 15 (v0.27.0's was 14): the header still
  carries 8 functions, and `glyd_gpu_mma_linear` takes the packs of a glyd-v4 save and refuses (`cudaErrorInvalidValue`)
  those of a glyd-v1 or glyd-v2 save, which `glyd_gpu_mma_unpack` still unpacks.
- The `mma12` layout stays the default on the A10, A100, H100 and GH200, and the KV cache defaults are as in v0.27.0
  (`kv` auto: on for an A100, an L4, an H100 and a GH200).

## v0.27.0 — 2026-10-03

- The lossless KV cache in vLLM: vLLM's KV cache held in fewer bits, every key and value read back as written, bit for
  bit. On the five models measured it holds 1.25x to 1.30x vLLM's tokens in the same memory, and on an A100, an L4, an
  H100 and a GH200 decoding is faster than with vLLM's own cache at every batch measured.
  - The option is `kv`: `auto` (the default), `lossless` or `off`, set with `GLYD_KV` or `--additional-config '{"glyd":
    {"kv": "lossless"}}'`. `auto` holds the cache on an A100, an L4, an H100 and a GH200 (by the name the GPU gives;
    measured on an A100 SXM4 40 GB, an L4, an H100 SXM and a GH200) and leaves vLLM's own cache on any other GPU, with
    a line in the log that says so (an L40S, an RTX 40, an H200 and an A10 are not measured yet); it leaves it where
    `exact` or `verify` is on too. `lossless` holds it on any GPU it supports and refuses with why where it cannot;
    `off` is vLLM's own. It works with any `fraction`, 0 included (bf16 weights with the cache held).
  - `glyd run` keeps vLLM's own cache unless `GLYD_KV` is set (`GLYD_KV=auto glyd run MODEL`); `glyd serve` and
    `vllm serve --quantization glyd` use `auto`.
  - A first start with the cache on sets it up once for the model, for the longest context the server will serve
    (4,096, 8,192, 16,384, 32,768 or 40,960 tokens), and keeps the result in `~/.cache/glyd/kv` (`$GLYD_CACHE/kv`). On
    an L4 that took 130 s for 8,192 tokens (through `glyd run`) and 217 s for Qwen3-8B's whole window of 40,960 tokens
    (the file 3.9 MB). A window past 40,960 tokens keeps vLLM's own cache (`auto` and `lossless` alike, with one line
    that says why).
  - `kv: lossless` is refused, with why, for tensor, pipeline and context parallel, speculative decoding, sliding-window,
    linear-attention and state-space layers, MLA, LoRA, KV connectors and offloading, `--kv-cache-dtype` other than
    auto, head sizes other than 128, more than 8 query heads to a KV head, a model that is not bf16, another attention
    backend, GPUs other than Ampere, Ada and Hopper, and a model whose keys and values it cannot hold well.
  - What is exact: the stored values. Every value read back was the value written: 0 of 25,683,296,256 differ in a stress
    run, and `verify`, which compares every write with a bf16 copy, found none that differs in 6,329,327,616 values
    (Qwen3-8B). Prompt logprobs are vLLM's bit for bit (a 36,000-token prompt: 35,999 of 35,999; 14 of 14 prompts with
    chunked prefill on Llama-3.1-8B). A decode step's attention is not bit-equal to vLLM's, so greedy tokens can part
    from vLLM's after some tokens (that 36,000-token prompt: the same for the first 19 of 64), as they do with vLLM's
    own attention when one of its settings changes. In the prefix-hit scenario on an A100 (14 prompts, one request at a
    time) 13 of 14 first tokens were vLLM's bit for bit and 8 of 14 sequences of 64 tokens identical (vLLM's own with the
    setting changed: 13 and 9); with `exact`, which runs vLLM's own attention for decode steps too, 14 of 14 and 14 of
    14.
  - Measured against vLLM's own cache, Qwen3-8B, vLLM 0.30.0 in its default mode (compiled, CUDA graphs), 128 new tokens
    a request, the tokens a second at the same batch:
    - On an L4: 1.023x (1 request of 8,192 tokens), 1.052x (3 of 8,192), 1.047x (24 of 1,024), 1.053x (6 of 4,096) and
      1.007x (1 of 1,024); a decode step 1.005x to 1.053x faster; the KV cache 41,408 tokens against 32,208 (1.286x).
      With `vllm bench serve` (1,024 tokens in and 256 out, every pass with prompts of its own, 0.0% prefix-cache hits),
      saturated: 0.93 requests a second against 0.76 (1.23x) with the cache alone, on 34,912 KV tokens against 27,024
      (1.29x); 1.11x at 1 request a second; one user's token 60.2 ms against 60.6 (0.99x). With Glyd's weights and the
      cache together, against bf16: 1.20 requests a second against 0.76 (**1.59x**) with **2.64x the KV tokens**
      (71,248 against 27,024), the first token 0.58x and each token 1.55x as long.
    - On an A100 SXM4 40 GB: 1.032x (1 of 8,192) and 1.018x (1 of 1,024); a decode step 1.013x to 1.097x faster; the KV
      cache 177,392 tokens against 136,592 (1.299x). With `vllm bench serve`, 1,024 tokens in and 256 out, saturated:
      7.62 requests a second against 5.92 (1.29x), each token 59.0 ms against 63.5 (0.93x), the first token 12,408 ms
      against 15,319 (0.81x), on 183,424 KV tokens against 141,040 (1.30x); at 1 request a second and for one user
      within 4% of vLLM's.
    - On an H100 SXM: 1.005x (1 of 1,024) to 1.197x (32 of 8,192), and 1.342x with each cache at the largest batch it
      holds (46 against 60 requests of 8,192 tokens); the KV cache 499,312 tokens against 382,448 (1.306x). With
      `vllm bench serve`, 1,024 tokens in and 256 out, saturated: 21.68 requests a second against 20.58 (1.05x), each
      token 31.2 ms against 33.9 (0.92x), the first token 1.02x, on 510,288 KV tokens against 388,928 (1.31x). With 8,192
      tokens in and 256 out, saturated, it served more requests a second and its first token came sooner, but each
      generated token took longer: 2.80 requests a second against 2.67 (1.05x), the first token after 8,196 ms against
      9,199 (0.89x), each token 49.2 ms against 43.9 (1.12x as long). In that run the KV cache held 494,256 tokens
      against 377,024 (1.31x) and the model's memory was 1.07x (16.34 against 15.27 GiB).
    - On a GH200: 1.003x (1 of 1,024) to 1.187x (32 of 8,192), and 1.305x with each cache at the largest batch it
      holds (58 against 76 requests of 8,192 tokens); the KV cache 630,112 tokens against 482,864 (1.305x). With
      `vllm bench serve`, 1,024 tokens in and 256 out, saturated: 22.47 requests a second against 21.18 (1.06x), each
      token 29.3 ms against 32.1 (0.91x), the first token 1.01x, on 641,072 KV tokens against 489,344 (1.31x). With 8,192
      tokens in and 256 out, saturated: 3.12 requests a second against 2.78 (1.12x), the first token after 7,944 ms
      against 8,321 (0.95x), each token 47.8 ms against 49.5 (0.97x). An H200 is not measured yet.
    - The KV cache on five models, an L4, eager, `--max-model-len 8704`: Qwen3-4B 1.2982x, Qwen3-8B 1.2834x,
      Qwen2.5-7B 1.2773x, Mistral-7B-v0.3 1.2743x, Llama-3.1-8B 1.2526x.
  - Prompts of a model's rare tokens (tokens whose embeddings were never trained: Llama-3.1-8B has 289, Mistral-7B-v0.3
    902, the Qwen models none) are the cache's known limit. 40 of them of 1,400 tokens at once with 8 ordinary prompts:
    all 40 served on every one of the five models, none ended with an error; the flood ran at 0.88x (Llama-3.1-8B) and
    0.77x (Mistral-7B-v0.3) of vLLM's prompt tokens a second, and at 1.00x to 1.01x on the Qwen models. The ordinary
    prompts sent with it were not held behind it: 8.1 s on Mistral-7B-v0.3 and 10.5 s on Llama-3.1-8B, where vLLM's own
    took 19.0 s and 19.8 s.
  - The model checks against vLLM's own pass on all five models (13 of 13 on Qwen3-4B and Qwen2.5-7B, 21 of 21 on
    Qwen3-8B, Mistral-7B-v0.3 and Llama-3.1-8B); Llama-3.1-8B's full run passes 34 of 35, the one miss being the
    prefix-hit check, where 13 of 14 first tokens were vLLM's bit for bit. On the H100 and the GH200 the kernels'
    81 of 81 checks and the prefix-caching, chunked-prefill and `exact` checks, 12 of 12, pass.

  Logs: [benchmarks/gpu/l4-vllm-kv-step-2026-10-02](benchmarks/gpu/l4-vllm-kv-step-2026-10-02),
  [l4-vllm-kv-graphs-2026-10-01](benchmarks/gpu/l4-vllm-kv-graphs-2026-10-01),
  [a100-vllm-kv-step-2026-10-02](benchmarks/gpu/a100-vllm-kv-step-2026-10-02),
  [a100-vllm-kv-prefix-2026-10-02](benchmarks/gpu/a100-vllm-kv-prefix-2026-10-02),
  [h100-vllm-kv-2026-10-02](benchmarks/gpu/h100-vllm-kv-2026-10-02),
  [gh200-vllm-kv-2026-10-03](benchmarks/gpu/gh200-vllm-kv-2026-10-03),
  [l4-vllm-kv-window-2026-10-02](benchmarks/gpu/l4-vllm-kv-window-2026-10-02),
  [l4-vllm-kv-wait-2026-10-02](benchmarks/gpu/l4-vllm-kv-wait-2026-10-02).
- The GPU parts ship compiled, as the new `glyd-gpu` package: Glyd's GPU half (`glyd.from_pretrained`, the vLLM plugin,
  `glyd run`, `glyd serve`, `glyd pack`, `glyd verify` and `python -m glyd_gpu`) is compiled wheels for Linux x86_64 and
  aarch64. `glyd` stays the public package, with a thin `glyd.gpu` that re-exports the package's API and says what to
  install where it is missing.
  - The install commands are the same: `curl -LsSf https://getglyd.com/install.sh | sh`, `glyd run MODEL`, `pip install
    "glyd[gpu]"` and `pip install "glyd[vllm]"` (each brings `glyd-gpu` of the same version).
  - The license is unchanged: the Business Source License 1.1, on the same terms as before. Versions up to v0.26.0
    stay source-available in their tags.
  - The C API's public header, `glyd_gpu.h`, comes in the `glyd-gpu` wheel with the libraries (CUDA 12 and 13) and
    carries 8 functions: the version, the text of an error, and for each of the two layouts a product with its
    workspace query and an unpack to bf16, bit for bit. The C API is version 14; v0.26.0's header declared 52
    functions (version 7), and it and its libraries stay in that release. The release no longer carries separate CUDA
    library downloads.
  - The compiled GPU package exposes only its public C functions.
  - `glyd pack` and `glyd verify` are the Python tool's commands, as `glyd run` is (Linux, an NVIDIA GPU); the
    `glyd-gpu` program and crate are gone. The release's tarballs and Homebrew carry `glyd` and `glyd-store`.
- Fixes: with transformers 5.18, Inkling's embedding, whose rows are normed after the lookup, is packed with its norm
  kept and gives what it gave bit for bit, and several embedding classes that are not plain lookups are no longer packed.
  `glyd run` with the cache on no longer cuts the window to fit it: a window up to 40,960 tokens keeps the lossless
  cache and a longer one keeps vLLM's.
- Corrected serving numbers. The `vllm bench serve` rows published in v0.26.0 came from a benchmark whose passes
  repeated prompts, so a large KV cache could serve some of them from vLLM's prefix cache; each pass now uses new
  prompts and every summary prints each server's prefix-cache hit rate. The rows measured again that way (Glyd's
  requests a second against bf16's, saturated):

  | GPU | Model | Saturated requests/s, v0.26.0 | Saturated requests/s, now | Prefix-cache hit rate, bf16 / Glyd, v0.26.0 | Prefix-cache hit rate, now |
  | :--- | :--- | ---: | ---: | :--- | :--- |
  | A100 40 GB | Qwen3-8B | 1.19x | **0.98x** (5.73 against 5.85) | 43.1% / 53.5% | 1.3% / 1.3% |
  | A100 40 GB | Qwen3-14B | 1.65x | **1.28x** (3.37 against 2.63) | 40.8% / 52.7% | 0.0% / 0.0% |
  | GH200 | Qwen3-8B | 0.92x | **0.93x** (19.61 against 21.16) | 46.1% / 46.8% | 0.9% / 1.0% |
  | GH200 | Qwen3-32B | 0.88x | **0.89x** (3.88 against 4.36) | 53.5% / 46.3% | 0.0% / 0.0% |
  | H100 SXM | Qwen3-30B-A3B | 0.95x | **0.84x** (10.07 against 12.03) | 46.1% / 51.4% | 1.1% / 1.0% |
  | L4 | Qwen3-8B | 1.33x | 1.33x, unchanged (1.39x measured again: 1.05 against 0.76) | 0.0% / 48.3% | 0.1% / 0.2% |
  | A10 | Qwen3-8B | 1.31x | 1.31x, unchanged (its logs show no hits; not measured again) | 0.0% / 0.0% | |

  - The L4's saturated pass served nothing from the cache (its Glyd server's hit rate rose only in the pass at 1
    request a second), so its 1.33x stands. At 1 request a second its first token is 68% sooner than bf16's (2,323 ms
    against 739), not 85% sooner, and its requests a second 1.18x, not 1.15x.
  - The Qwen3-8B run on the A100 and the run on the H100 have hit rates just above the summary's 1% line (1.3% and 1.1%),
    the same on both sides; on the L4 a run with one repeated prompt of 328 (hit rates 1.1% to 1.2%) and one with none
    (0.0%) gave saturated rows within 1.4%.
  - The GH200's rows moved by 0.01x. 2x RTX A6000 (Qwen3-30B-A3B): being re-measured after a benchmark fix; v0.26.0's
    row for it is withdrawn until then.

  Logs: [benchmarks/gpu/vllm-m3-a100-40gb-new-prompts-2026-10-03](benchmarks/gpu/vllm-m3-a100-40gb-new-prompts-2026-10-03),
  [vllm-m3-gh200-new-prompts-2026-10-03](benchmarks/gpu/vllm-m3-gh200-new-prompts-2026-10-03),
  [vllm-m6-h100-new-prompts-2026-10-03](benchmarks/gpu/vllm-m6-h100-new-prompts-2026-10-03),
  [l4-vllm-m5-new-prompts-2026-10-03](benchmarks/gpu/l4-vllm-m5-new-prompts-2026-10-03); the v0.26.0 runs' hit rates
  are in their own logs ([vllm-m3-a100-40gb-2026-09-30](benchmarks/gpu/vllm-m3-a100-40gb-2026-09-30),
  [vllm-m3-gh200-2026-09-30](benchmarks/gpu/vllm-m3-gh200-2026-09-30), [vllm-m6-h100-2026-10-01](benchmarks/gpu/vllm-m6-h100-2026-10-01), [l4-vllm-m5-2026-09-30](benchmarks/gpu/l4-vllm-m5-2026-09-30)).

## v0.26.0 — 2026-10-01

- A model on an NVIDIA GPU with no flags to find: `curl -LsSf https://getglyd.com/install.sh | sh`, then `glyd run
  Qwen/Qwen3-8B`. The script (`scripts/install.sh`) installs uv where there is none, then Glyd with vLLM and PyTorch
  as an isolated tool on a Python 3.12 that uv manages (no sudo, no virtual environment, no pip; the release is
  pinned, so no pre-release of a dependency is taken), and ends with `glyd doctor`. Where the machine has no gcc or
  clang, it adds ziglang (a C compiler from PyPI, no sudo) and `glyd run` hands vLLM that as `$CC`.
- `glyd run MODEL` checks the GPU, the driver against the CUDA PyTorch was built for (580 or newer for the CUDA 13
  build vLLM 0.30 installs), a C compiler and Python.h, vLLM's version, the model (not found, gated, not bf16),
  whether it fits the memory free now (naming the largest model of its family that does, where it does not), the disk
  the download needs and the port. It downloads the model with one progress bar, picks the settings and prints them on
  one line, starts vLLM with its log in a file, and chats in the terminal (streamed, thinking shown apart; `/bye`,
  `/clear`, `/think`) and at a chat page the same server shows at its address (`--middleware glyd.gpu.page.ChatPage`:
  one HTML file with no external resource, thinking in a collapsible block, a context meter, a clear state where the
  conversation has outgrown the model's window).
- The settings `glyd run` picks: `--gpu-memory-utilization` from the card's own total and free memory, the longest
  context its KV cache holds (at most the model's own), the layout, eager mode (on an L4 with Qwen3-8B one user's
  tokens a second were within 2% of compiled, 8 users' within 3%, and the server was up in 47 seconds against 2
  minutes 45; `-- --no-enforce-eager` compiles it), `VLLM_USE_FLASHINFER_SAMPLER=0` (the sampler that needs no nvcc),
  and the tool-call and reasoning parsers by family (Qwen3 hermes and qwen3, Qwen2.5 hermes, Llama 3.x llama3_json,
  Mistral mistral, Qwen3-Coder, DeepSeek-R1 distills). Any vLLM flag after `--` wins over them.
- `glyd run MODEL --prompt "..."` prints one answer for scripts. `glyd serve MODEL` leaves the server up as an OpenAI
  API. `glyd doctor` reports the GPU, driver, CUDA, free memory, compilers, versions and which 8B, 14B and 32B models
  fit. `glyd login` saves a Hugging Face token. Any other `glyd` command is the compression program's (the Rust
  `glyd`, found on PATH). The two commands were run from nothing, in a container with no CUDA toolkit and no compiler,
  as a user that is not root (the chat page, the API, the thinking apart, a conversation longer than the window, Open
  WebUI by uvx and by Docker with and without host networking), at a 24 GB, a 16 GB and an 8 GB card's memory, and CI
  runs `install.sh` from each release's tag ([gpu/vllm/README.md](gpu/vllm/README.md#local-chat-like-ollama),
  [benchmarks/gpu/l4-onboarding-2026-10-01](benchmarks/gpu/l4-onboarding-2026-10-01)).
- `glyd run`, `glyd serve` and `scripts/install.sh`, from the review of v0.26.0rc3:
  - A server with an API key now starts (`glyd serve -- --api-key KEY`).
  - The server on 127.0.0.1 answers this computer's programs and its own page only: a Host that is not localhost,
    127.0.0.1 or [::1] is refused with 421 (DNS rebinding), an Origin that is not its own with 403, and vLLM's CORS is
    limited to its addresses.
  - The key goes to the server in `VLLM_API_KEY` (a `-- --api-key` is moved there and said so), so it is on no command
    line of the server and in no log. `-- --hf-token` is moved to `HF_TOKEN` the same way. The note for a server on
    another address names plain HTTP and what a key does not guard (the chat page, `/health`, `/metrics`, `/version`,
    `/tokenize`, `/detokenize`, `/docs`).
  - The install script is one function called on its last line, so a cut-short download runs nothing. It installs uv
    at a pinned version, checked against its sha256, and Glyd's packages at the versions the acceptance run installed
    (`GLYD_CONSTRAINTS=none` to resolve fresh). It no longer passes `--force`, and stops where `~/.local/bin/glyd` is
    a program uv did not put there. It says before it edits a shell startup file, says where another `glyd` comes
    first on PATH with the line to add, and checks HOME, 10 GB of disk and uv's age first.
  - On a Mac, or where there is no NVIDIA GPU, it installs the compression program from the release's tarball (checked
    against its sha256) and says that `glyd run` needs Linux with an NVIDIA GPU. `glyd doctor` reports such a machine
    without failing.
  - The Rust `glyd` passes `run`, `serve`, `doctor` and `login` to the Python tool (`GLYD_FORWARDED` guards against
    loops) and says plainly where there is none; a file named run is `./run`. The Python `glyd` finds a compression
    program that is a wrapper script, skips an empty PATH entry, and where there is none hints `cargo install --git
    ...`.
  - In the terminal chat, control and escape sequences in a model's text are removed. An error, a connection closed
    mid-answer, a cut message and an empty answer are said in plain words and the question is kept. Ctrl-C while the
    model loads stops everything it started. A full disk, an interrupted download, a float16 checkpoint (refused
    before its download), a bad `glyd login` token, two GPUs of which one is too old, MIG, a context longer than the
    model's window and a port that is not a number each end in a message with the next step.
  - A machine with no GPU says what `glyd run` needs even with input at its end (a CI step's, cron's). A SIGTERM or
    SIGHUP during a download ends it at once. Several keys after `-- --api-key` are refused. A MIG-enabled GPU is not
    picked ahead of a usable one.
  - Open WebUI's commands no longer set `WEBUI_AUTH=False`: the first account made on its first visit is the
    administrator, and `CORS_ALLOW_ORIGIN` is set to the page's own addresses (its default, `*`, handed the
    administrator's token to any page's script where the login is off: measured on 0.11.4). A short note in the README
    says what the no-login setting leaves open, DNS rebinding included, which Open WebUI does not check for.
- vLLM serves Glyd: `pip install "glyd[vllm]"`, then `vllm serve MODEL --quantization glyd`.
  - The `glyd` package's entry point for vLLM (`vllm.general_plugins`) loads the plugin where vLLM is 0.30, the
    release it is tested with (`glyd[vllm]` pins `vllm>=0.30,<0.31`). With another it logs one line and loads nothing,
    and `--quantization glyd` stops with why.
  - A bf16 checkpoint's Linears are packed on the GPU as each layer loads (the peak: the packs and a layer). A
    checkpoint missing a piece of a layer (a merged qkv's k, an expert's up) is refused, naming the layer and the
    piece, where vLLM's bf16 runs it with that memory never written. A model whose packs cannot fit the GPU's free
    memory is refused before it loads, with the numbers.
  - A glyd save loads as saved. Saves of Qwen3 and Llama models are checked; another family's is refused, naming its
    bf16 source.
  - torch.compile takes each product as one op (`glyd::vllm_linear`) and vLLM's CUDA graphs capture it. Embeddings,
    norms, attention and the KV cache stay vLLM's. vLLM sizes its KV cache after the weights load, so the memory the
    packs save becomes KV cache.
  - The options go in `--additional-config '{"glyd": {...}}'`, a checkpoint's `quantization_config`, or `GLYD_LAYOUT`,
    `GLYD_EXACT` and `GLYD_VERIFY`; another key, or a flag not true or false, is refused. `layout` is `auto` by
    default, which picks the layout for the GPU. `verify` also checks a save's other tensors by their sha256, and a
    save packed again in the other layout against the save. A change of layout, mode or checkpoint never loads
    another's compiled graph ([gpu/vllm/README.md](gpu/vllm/README.md)).
  - The plugin ran on an L4, an A10, an A100 SXM4 40 GB, a GH200, an H100 SXM and two RTX A6000s (the checks and
    benches below). Any GPU from Ampere loads it. An H100 PCIe, an H200, an A100 80 GB, an A800 and Blackwell were not
    run: they take the library's settings for their class, not measured through vLLM.
- Measured with `vllm bench serve`, bf16 against Glyd at the same `--gpu-memory-utilization 0.9`, servers warm, 1,024
  tokens in and 256 out, v0.25.1's library:
  - On an L4, an A10 and an A100 40 GB (Qwen3-8B; Qwen3-14B too on the A100), Glyd held 1.14-1.89x bf16's KV cache and
    served 1.19-1.65x its requests a second saturated, the first token 25-57% sooner. At low load (1 request a second,
    0.25 on the L4) each token came 10-21% sooner there, and the first 16-18% later. Saturated, each token took 30-42%
    longer on the L4 and A10, and was within 4% on the A100.
  - On a GH200, Qwen3-8B and Qwen3-32B: 1.04x and 1.66x the KV cache, but 0.92x and 0.88x the requests a second
    saturated (Hopper's gap is not profiled yet), each token at saturation 9% and 82% slower, and at low load the
    first token 4% and 28% later.
  - On an H100 SXM, Qwen3-30B-A3B (a mixture of experts, one GPU; the v0.26.0 candidate's library, whose behavior for
    the plugin is v0.25.1's): 2.11x the KV cache and 0.95x the requests a second saturated, where bf16 filled its KV
    cache (104 requests running, 152 waiting) and Glyd ran 220 at the most. At saturation the first token was 74%
    sooner and each token 118% slower; at low load the first token 39% later and each token 8% later.

  Logs: [benchmarks/gpu/l4-vllm-m5-2026-09-30](benchmarks/gpu/l4-vllm-m5-2026-09-30),
  [vllm-m3-a10-2026-09-30](benchmarks/gpu/vllm-m3-a10-2026-09-30),
  [vllm-m3-a100-40gb-2026-09-30](benchmarks/gpu/vllm-m3-a100-40gb-2026-09-30),
  [vllm-m3-gh200-2026-09-30](benchmarks/gpu/vllm-m3-gh200-2026-09-30),
  [vllm-m6-h100-2026-10-01](benchmarks/gpu/vllm-m6-h100-2026-10-01).
- Checked against vLLM's own bf16 (`gpu/vllm/check_vllm.py`): Qwen3-1.7B, Qwen3-4B-Instruct-2507, Qwen3-8B,
  Yi-1.5-6B-Chat (the Llama architecture), granite-3.1-3b-a800m-instruct (a mixture of experts) and
  Qwen2.5-1.5B-Instruct (Linears with biases) on an L4, and Qwen3-8B on an A10, an A100, a GH200 and an H100 SXM.
  Every pack decoded to its weights bit for bit, and every product was within 6.2e-3 of the same product on the exact
  weights. The fused tokens were within vLLM's own bf16 noise, bf16 eager's against bf16 with CUDA graphs: fed the
  1,536-token continuation bf16 generated, Glyd ranked 0.988-0.997 of its tokens first and bf16 eager 0.987-0.995.
  Glyd's share was at or above bf16 eager's for 18 of the 20 model, GPU and layout pairs, and 0.13 and 0.20 points
  under it for the other two.
- `exact` in vLLM runs vLLM's own bf16 product on the exactly rebuilt weights.
  - With `--enforce-eager` the logits are vLLM's bf16 eager's bit for bit on every model and GPU checked (above).
    Compiled, they are compiled bf16's in inductor's deterministic mode (`--compilation-config
    '{"inductor_compile_config": {"deterministic": true, "combo_kernels": true, "benchmark_combo_kernel": false}}'`).
    Without that mode compiled logits, bf16's too, differ from one process to the next, so `exact` compiled is refused
    without it.
  - It is refused compiled too where a packed Linear has a bias (Qwen2.5's q, k and v); eager, those give bf16's bits
    (Qwen2.5-1.5B-Instruct on an L4).
  - The mode cost nothing measurable on an L4 (Qwen3-8B's tokens/s at 1, 8 and 32 sequences within 1%, bf16's and
    Glyd's), and in it fused Glyd compiled is the same from one run to the next too.
  - Fused products are refused under `VLLM_BATCH_INVARIANT`, which asks for every product's bits not to depend on the
    batch.
- Speculative decoding in vLLM runs on Glyd's packs. On an L4, Qwen3-8B, one user, greedy: Glyd with an EAGLE-3 draft
  (`RedHatAI/Qwen3-8B-speculator.eagle3`) made 55.0 tokens a second on prompts that edit a given text or code and 38.9
  on chat, against bf16's 16.6 and 16.7 without speculation, and 43.3 and 30.3 with the same draft (which did not fit
  the L4 at vLLM's default memory settings, bf16's weights and the draft leaving no KV cache); n-gram prompt lookup,
  35.5 and 22.1. With speculation, exact eager gave bf16 eager's tokens, 10 of 10 requests with each draft.
  Speculation's greedy tokens can differ from plain decoding's, in vLLM's bf16 too (eager, 5 and 7 of 10 requests
  parted with n-gram and EAGLE-3). Under `VLLM_BATCH_INVARIANT=1` they are plain decoding's, bf16's and exact mode's
  alike (10 of 10). vLLM keeps an EAGLE-3 draft bf16 under `--quantization glyd`; with `"quantization": "glyd"` in
  `--speculative-config` it is packed too, sized by its own config
  ([benchmarks/gpu/l4-vllm-spec-2026-09-30](benchmarks/gpu/l4-vllm-spec-2026-09-30)).
- Mixtures of experts in vLLM (its fused MoE layer): each layer's experts are packed together and captured in vLLM's
  CUDA graphs. With `exact`, the experts run through vLLM's own Triton MoE kernel; it is refused where vLLM picks
  another kernel for bf16's experts. Experts with biases, activations other than SiLU, expert parallelism, or sizes
  the packing does not suit stay bf16, with a warning.
  - Long prompts take a faster path: granite-3.1-3b-a800m-instruct's layer on an L4 took 0.97x the time of the path
    before at 1,152 tokens and 0.65x at 8,192, and a prompt of 4,096 tokens 19% less GPU time a step. It uses extra
    memory for one layer's experts. `GLYD_MOE_DECODE_MIN` moves the prompt length from which it is taken (-1: never)
    ([benchmarks/gpu/l4-vllm-moe-routes-2026-09-30](benchmarks/gpu/l4-vllm-moe-routes-2026-09-30)).
  - granite-3.1-3b-a800m-instruct on an L4 passed every check, exact eager and compiled in the deterministic mode
    bf16's bits ([benchmarks/gpu/l4-vllm-m4-2026-09-30](benchmarks/gpu/l4-vllm-m4-2026-09-30)).
  - Over two RTX A6000s, tensor parallel (each rank packs its shard): Qwen3-8B's and granite's checks passed but one,
    where exact compiled was refused in the workers and the check did not see Glyd's message; Qwen3-30B-A3B's, all 5,
    exact eager bit for bit. Serving Qwen3-30B-A3B there, Glyd held 1.67x bf16's KV cache and served as many requests
    a second at 1 a second, each token 7% sooner, but from 4 a second 0.87-0.88x, each token 28-59% later
    ([benchmarks/gpu/vllm-m4-2xa6000-2026-09-30](benchmarks/gpu/vllm-m4-2xa6000-2026-09-30)).
- Refused at start in vLLM, with why (over several GPUs too, Glyd's message is the error the user sees): dual-batch
  overlap (`--enable-dbo`), LoRA, weight offloading and sleep mode; a glyd save over several GPUs, one with a mixture
  of experts' packs, or one of a family other than Qwen3's and Llama's (their bf16 checkpoints load); exact under
  torch.compile where a packed Linear has a bias; fused products under `VLLM_BATCH_INVARIANT`.
- Long prompts are faster on an A100 SXM4 40 GB, a GH200 and an H100 SXM (measured; opt-in in the C API, below). One
  forward pass as a ratio of v0.25.1's time, the same model and prompt in one process, the median of 3 rounds each way
  in turn (`e2e.py --prefill --merge --without-split --rounds 3`; each ratio is the median of the rounds' own ratios,
  so not quite the ratio of the times' medians: 101.2 ms at 1024 against 115.1 is 0.879; bf16's 93.0):

  | GPU            | Model     |   769 |  1024 |  2048 |  4096 |  8192 |
  | :------------- | :-------- | ----: | ----: | ----: | ----: | ----: |
  | A100 SXM4 40GB | Qwen3-8B  | 0.899 | 0.876 | 0.959 | 0.971 | 0.994 |
  | A100 SXM4 40GB | Qwen3-14B | 0.845 | 0.864 | 0.916 | 0.947 | 0.968 |
  | GH200          | Qwen3-32B |       |       | 0.909 | 0.940 | 0.952 |
  | GH200          | Qwen3-8B  |       |       | 0.978 | 0.994 | 0.994 |
  | H100 SXM       | Qwen3-14B |       |       | 0.893 | 0.937 | 0.938 |

  (Columns are prompt lengths in tokens; empty cells were not measured in this comparison. The H100 SXM was run with
  `GLYD_SPLIT_MIN=2048`.)
  - It is used for 12-bit prompts where it was measured faster. It is not taken for Qwen3-8B at 8192 tokens on the
    A100 (0.994) or for Qwen3-8B on the GH200, which gained 2.2% at 2048 alone. At 1024 tokens on the GH200 it was
    slower (1.106 and 1.012 of v0.25.0's time).
  - An H200, an H100 NVL and the PCIe cards keep v0.25.1's behavior until a session measures them, and nothing past
    8192 tokens takes it, not measured. It is taken on an A100 SXM4 80 GB or an A800 SXM4 too, not measured there.
    Never on a MIG slice.
  - It needs extra GPU memory: 600 MiB for Qwen3-8B, 1.0 GiB for 14B, 1.5 GiB for 32B, and a 32 MiB cuBLAS workspace.
    Measured on an A100-SXM4-40GB, a GH200 480GB and an H100 80GB HBM3, the SXM5.
  - Its results are the same bits run to run and prompt to prompt within a process, but not bit for bit bf16's, so
    `exact=True` never takes it.
  - Where it cannot run (the JIT build, a driver older than CUDA 12.5 (with a warning), too little memory, a CUDA
    graph capture, a torch.compile graph) a prompt takes the path before it. `GLYD_SPLIT_MIN=-1` turns it off;
    `GLYD_SPLIT_MIN`, `GLYD_SPLIT_MAX` and `GLYD_SPLIT_SMS` change the prompt lengths it covers and the part of the
    GPU it uses.
  - A stress check (`gpu/split_stress.py`, in test_gpu.py quick) of every Qwen3 layer's matrices, 0.6B-32B, at
    769-4096 tokens, 36 passes: 16,512 products the same bits across layers and passes, within 1e-2 of fp32, on an L4,
    an A100, a GH200 and an H100 SXM ([benchmarks/gpu/option2-2026-09-29](benchmarks/gpu/option2-2026-09-29), the H100
    SXM's in its `h100-sxm-measure`).
- C API version 7 adds `glyd_gpu_ring_create`, `_destroy`, `_split`, `_reset`, `glyd_gpu_mma12_ring_queue`,
  `glyd_gpu_mma12_ring_linear` (with the caller's cuBLAS as `glyd_gpu_blas`: the library does not link it),
  `glyd_gpu_mma12_unpack_split`, the route `GLYD_GPU_ROUTE_SPLIT`, `glyd_gpu_mma12_split_sms`, the GPU classes
  `GLYD_GPU_PCIE`, `GLYD_GPU_GH200` and `GLYD_GPU_H100` (an H100 NVL and an H200 stay 90), and `GLYD_GPU_WITH_SPLIT`
  (a GPU code's routes with SPLIT). The route is opt-in: only a code with that flag gets it, which the glyd package's
  Linears ask for where it can run. `glyd_gpu_*_linear`'s own route (-1) never takes it, so the C API's other callers
  (the glyd-gpu crate, the vLLM plugin) keep v0.25.1's behavior. v0.25's libraries (version 5) and builds from before
  the route was opt-in (version 6) are refused by this package and the glyd-gpu crate (`Route::Split`, `PCIE`,
  `GH200`, `H100`, `WITH_SPLIT`, `Library::split_sms`; the ring declared, not wrapped yet).
- `gpu/e2e.py --without-split` times a prompt again with the route off in the same process (`--rounds N`: N times each
  way in turn). `--breakdown` gives a pass's host time and its GPU time by kind of kernel.
- `gpu/respond.py`: how fast a model responds through `generate()`: its time to first token for prompts of 128-8192
  tokens, its tokens a second at 1, 8 and 32 sequences, and a chat and a long-document mix, in four modes a process
  each: bf16 eager, bf16 compiled (`fast_generate`, the same calls compiled as Glyd's default), Glyd's default and
  `exact=True`. Glyd's default is compared with bf16 compiled alone, the same path.
  - Its tokens a second over bf16 compiled's at 1 / 8 / 32 sequences, on a GH200 (v0.25.1): Qwen3-8B 1.06 / 1.21 /
    1.20x, Qwen3-32B 1.19 / 1.33 / 1.30x. On an L4 (Qwen3-8B, v0.25.1's behavior) 1.27 / 1.27 / 1.22x. On an A10
    (Qwen3-8B, v0.25.1) 1.31 / 0.94 / 1.11x (at 8 sequences, both eager, the GPU busy 68-73% of each second under Glyd
    against 96-98% under bf16), where Qwen3-14B's Glyd default ran at 20.54 GB and its bf16 did not fit. On an A100
    SXM4 40 GB at v0.25.1's behavior (before this release's long-prompt path) Qwen3-8B 1.23 / 1.05 / 1.04x and
    Qwen3-14B 1.27 / 1.05 / 1.05x, the chat mix's total 0.82x and 0.79x.
  - On the GH200 greedy tokens did not repeat from one identical call to the next at 8 and 32 sequences, bf16 eager's
    own included, nor compiled at one sequence, so no mode's tokens there are compared with bf16's; where bf16 eager's
    repeated, exact's were its tokens. The job that traced it (`benchmarks/gpu/repro-2026-09-30`, an H100 SXM,
    Qwen3-8B eager, v0.25.1's tree) found PyTorch's cuDNN attention kernel the first call to differ between two
    identical `generate()` calls, at 8 and 32 sequences, bf16 and exact alike: at 32 sequences 4 of 154 attention
    calls and none of 1,105 matrix products gave another output. At 1 sequence nothing differed.
  - `resp_job.sh` runs the modes unattended in 35 minutes on a GH200 (Qwen3-8B and 32B), an A100 or an A10
    ([benchmarks/gpu/respond-2026-09-29](benchmarks/gpu/respond-2026-09-29)).
- `fraction` in vLLM (`--additional-config '{"glyd": {"fraction": 0.5}}'`, or `GLYD_FRACTION`) packs only that share
  of the decoder layers and leaves the rest as vLLM runs them without a quantization, so that a server can keep some
  of the memory the packs save and skip some of the rebuild each step costs. The layers packed are floor(L f) of L,
  spread evenly over the depth, a layer's Linears together; 0 is vLLM's bf16 (nothing packed, Glyd's library not
  loaded) and 1, the default, every layer as before. A value outside 0 to 1 is refused, and a glyd save takes only 1.
  - On an L4 with Qwen3-8B (`vllm bench serve`, servers warm, the smallest layout, `mma`; "at once" is every request
    sent at once), against bf16's 0.75 requests a second at once, each token 111.2 ms at once and 100.2 ms at 1
    request a second, and the first token 3,351 ms at 1 request a second:

    | Fraction                            |      0 |    0.5 |      1 |
    | :---------------------------------- | -----: | -----: | -----: |
    | Weights, GiB                        |  15.27 |  13.65 |  11.83 |
    | KV cache, tokens                    | 27,024 | 37,904 | 51,040 |
    | Requests a second, at once          |   0.76 |   0.96 |   1.04 |
    | Each token, at once, ms             |  111.0 |  125.4 |  152.4 |
    | Each token, 1 request a second, ms  |  100.8 |   99.9 |   95.6 |
    | First token, 1 request a second, ms |  3,539 |  1,095 |    772 |

    ([benchmarks/gpu/l4-vllm-fraction-2026-09-30](benchmarks/gpu/l4-vllm-fraction-2026-09-30)).
  - On an 80 GB H100 SXM, Qwen3-32B's bf16 weights leave room for only 32,320 tokens of KV cache, and every packed
    fraction served more requests a second than bf16 (`vllm bench serve`, 192 prompts, 1,024 tokens in and 256 out,
    every request sent at once, each server started cold):

    | Fraction            |      0 |   0.25 |    0.5 |   0.75 |      1 |
    | :------------------ | -----: | -----: | -----: | -----: | -----: |
    | Weights, GiB        |  61.03 |  58.20 |  54.89 |  51.59 |  48.27 |
    | KV cache, tokens    | 32,320 | 43,872 | 57,392 | 70,912 | 84,528 |
    | Requests a second   |   2.51 |   2.85 |   3.54 |   3.50 |   3.91 |
    | Against bf16's 2.51 |        |  1.14x |  1.41x |  1.40x |  1.56x |

    The first token came after 33.0 s on average for bf16 and 20.0 s at fraction 1, each token 36.6 ms and 56.8
    ([benchmarks/gpu/l4-vllm-fraction-2026-09-30/h100-sxm](benchmarks/gpu/l4-vllm-fraction-2026-09-30/h100-sxm)).
  - `check_vllm.py --quick --fraction 0.5` passed all 18 checks on the L4: every pack decoded bit for bit, exact eager
    and compiled (deterministic mode) bf16's bits; fraction 0 in eager gave bf16 eager's tokens, logprobs and
    prompt_logprobs bit for bit; on granite-3.1-3b-a800m-instruct (a mixture of experts) 16 of 32 layers, their
    experts too, were packed, all 7 checks passed. Not measured yet on a GH200, where fraction 1 served 0.88x bf16's
    requests a second with Qwen3-32B.
- The local-chat quickstart (gpu/vllm/README.md) runs on a machine with no CUDA toolkit, and its load no longer fills
  the log. The command now sets `VLLM_USE_FLASHINFER_SAMPLER=0`, so vLLM samples with PyTorch and Triton instead of
  FlashInfer's sampler, which needs nvcc (the same tokens a second for 1 and for 8 users, and the same draws as
  FlashInfer's, which `flashinfer-jit-cache` provides without nvcc), and the plugin logs one warning at start where it
  finds no nvcc and the sampler on, naming both, and sets nothing. Loading no longer logs allocator warnings: on an L4
  held to the 14.48 GiB an RTX 4080 SUPER with a desktop leaves free, loading Qwen3-8B logged 0 allocator warnings,
  left 669 MiB free at the least, and held 11.39 GiB of weights and a KV cache of 1.83 GiB, 13,280 tokens; one user's
  tokens a second were 21.25 and 21.00 (greedy and top-p). `check_vllm.py --brief` passed on Qwen3-1.7B and
  granite-3.1-3b-a800m-instruct. The quickstart's Open WebUI runs by `uvx` or Docker, pinned to 0.11.4 with
  `ENABLE_PERSISTENT_CONFIG=False` (its connection is otherwise the first start's, and a later start with the
  variables lists no models), and the server takes `--enable-auto-tool-choice --tool-call-parser hermes
  --reasoning-parser qwen3` (Open WebUI's chats carry tools). `gpu/vllm/acceptance.sh` runs the quickstart's blocks
  from nothing, in a container with no nvcc, the GPU memory of a 16 GB card, a chat through the OpenAI API and through
  Open WebUI both ways, and passed
  ([benchmarks/gpu/l4-quickstart-2026-09-30](benchmarks/gpu/l4-quickstart-2026-09-30)).

## v0.25.1 — 2026-09-29

- Hopper: rebuilding the weights for long prompts and `exact=True` (steps and prompts, and a mixture of experts' exact
  mode) on the 12-bit layout is faster than in v0.25.0, which took 3.0-6.0% longer than before v0.25.0 (H100 SXM,
  GH200). On a GH200, the time to rebuild layer 10's weights of Qwen3-8B, 14B and 32B, over the time before v0.25.0:
  0.964-0.975 (v0.25.0 1.035-1.060). Measured on a GH200 alone; the H100 SXM, where v0.25.0's 3.0-5.8% was measured,
  and the H100 PCIe were not run again. GeForce Ada's, an A10's and an L40S's prompts and every other GPU keep
  v0.25.0's behavior (on an L4 this release's rebuild took 1.6-1.9% longer than v0.25.0's; the others were not
  measured). The same bits: the self-test and xcheck.py pass on the GH200, and on the L4 with this release's library
  ([benchmarks/gpu/decode-fix-2026-09-29](benchmarks/gpu/decode-fix-2026-09-29)).
- L4: long prompts are faster. Qwen3-8B, one forward pass, over bf16's time in the same run at 1024 / 2048 / 4096 /
  8192 tokens: `mma` +25.5 / +11.3 / +8.4 / +4.7% (were +27.8 / +31.0 / +37.9 / +98.4%), `mma12` at 4096 / 8192 +9.3 /
  +4.4% (were +19.8 / +105.0%); shorter prompts as before. The time to the first token through `generate()` moves with
  the pass.
  - `mma`, the smallest layout, stays the L4's default (33% less memory). For the fastest short prompts, at 25% less,
    load with `layout="mma12"`: its prompts took 5-20% less time than `mma`'s to 1536 tokens, and about the same from
    1792 (Qwen3-8B and Qwen3-4B-Instruct-2507).
  - The L4 is a GPU class of its own in the library's GPU codes (`GLYD_GPU_L4`; the glyd package and the glyd-gpu
    crate have it too, `L4`), so the L40 and RTX 6000 Ada, which share its compute capability and were not measured,
    keep their previous behavior. `GLYD_DEC_MIN` still moves the 12-bit layout's long-prompt point on any GPU
    ([benchmarks/gpu/l4-routes-2026-09-29](benchmarks/gpu/l4-routes-2026-09-29)).
- L40S: long prompts are faster. Qwen3-8B on an AWS g6e.xlarge, one forward pass, over bf16's time in the same run at
  1024 / 2048 / 3072 / 4096 / 8192 tokens: `mma` +30.3 / +11.9 / +8.0 / +10.9 / +3.8% (were +38.1 / +41.2 / +37.3 /
  +39.4 / +35.0%), `mma12` at 2048 / 3072 / 4096 / 8192 +12.9 / +7.7 / +11.3 / +3.9% (were +15.5 / +14.9 / +20.0 /
  +18.2%); shorter prompts as before. Qwen3-8B's working memory there is 0.40 GB (was 0.27).
  - The L40S's `mma12` prompts took 17.3 / 18.1 / 12.8 / 4.0% less time than `mma`'s at 512 / 768 / 1024 / 1536 tokens
    (at 512 tokens -0.3% over bf16's time, `mma`'s +20.6%) and were within 0.9% of them from 2048 tokens. `mma` stays
    its default (33% less memory; `layout="mma12"` for 25%).
  - The L40S is a GPU class of its own (`GLYD_GPU_L40S`; the package and the crate have it too), so the L40 and RTX
    6000 Ada keep their previous behavior until measured.
- `glyd_gpu_*_route` at M = INT64_MAX tokens gives the route before it, as `last` says (with `GLYD_WG_MAX` below
  INT64_MAX - 1; v0.25.0 gave another route there, on every GPU).
- This release's code (dc490e4) built by build_lib.sh and checked on an L4: the self-test, xcheck.py, check_capi.py
  (also with `GLYD_DEC_MIN` 1000 and 3000), test_gpu.py and the crate's tests pass
  ([benchmarks/gpu/decode-fix-2026-09-29/l4-head](https://github.com/surya-koritala/Glyd/tree/7d9e9be6f33395f39421304b33c9f8481afa5962/benchmarks/gpu/decode-fix-2026-09-29/l4-head)).

## v0.25.0 — 2026-09-29

- The 12-bit layout (`mma12`) is faster on the H100 and the A100 and the same on the A10 and L4, with the same size
  (12.04-12.07 bits a weight) and the same bits, so every product is bit for bit what it was. On an L4, an A10, an
  A100 SXM4 40 GB, an H100 PCIe and an H100 SXM (2026-09-29) every output of the layout was main's bits; models'
  logits and greedy tokens, fused and exact, the same as main's: Qwen3-1.7B and granite-3.1-3b-a800m-instruct on the
  L4, A10, A100 and H100 PCIe (round 1), and those two and Qwen3-4B-Instruct-2507 on an L4 on the release candidate.
  - A layer's time against the 12-bit layout's before, main's library and this release's in one process (layer 10 of
    Qwen3-8B with 4B-Instruct-2507, 14B or 32B, two runs each):
    - H100 SXM: faster, 0.933-0.969 at 32-1024 tokens (3.1-6.7% less; the H100 PCIe 0.942-0.991) and 0.986-0.992 at
      1-16.
    - A100: faster, 0.923-0.987 at 64-128 (5.5-7.7% less at 128), 0.969-0.982 at 256-768 (prompts) and 0.976-0.998 at
      1-16; the same to 1.5% faster at 32 (0.985-1.003).
    - A10 and L4: the same, 0.989-1.010 at 1-1024 tokens.
    - Slower: the weights' rebuild that exact mode and long prompts use takes 3.0-5.8% longer on the H100 SXM and
      1.0-1.6% on the A10 (0.998-1.012 on the A100, the same on the L4). Long prompts on Hopper and the A100, the
      A10's 12-bit prompts (their time not measured) and every step of exact mode use it
      ([benchmarks/gpu/splitbyte-2026-09-29](benchmarks/gpu/splitbyte-2026-09-29)).
  - The 12-bit layout's bytes change from v0.24's (v0.19-v0.24): the library refuses v0.24's packs with
    `cudaErrorInvalidValue`, so pack those models again. The C API is version 5. A glyd-v3 save of the layout before
    is refused as it loads: save it again. `glyd pack --layout mma12` packs the new layout on the CPU, byte for byte
    as `pack_mma12` does, and `glyd verify` decodes it and refuses a 12-bit pack of the layout before. `mma` saves
    (glyd-v1, glyd-v2) are unchanged.
- Saved models in the 12-bit layout too: `glyd.save_pretrained(model, path, layout="mma12")`, `python -m glyd.gpu pack
  MODEL OUT --layout mma12` and `glyd pack MODEL OUT --layout mma12` write glyd-v3, which an A10, A100 or H100 runs as
  saved. `from_pretrained` loads it as saved where the 12-bit layout is the one (else it decodes and packs again, as
  it does an `mma` save there; glyd 0.24 and before refuse glyd-v3 by its format). The same bytes from Rust and Python
  for the five models of `glyd pack` below, and `glyd verify` reads it. Loaded for the 12-bit layout on an RTX 4080
  SUPER (`layout="mma12"`, warm cache, three fresh processes each; measured on the 12-bit layout before this release's
  change, whose load is the same): granite-3.1-3b-a800m-instruct in 0.49 s against 1.32-1.33 s from the `mma` save and
  1.44-1.45 s from the bf16 checkpoint, Qwen3-4B-Instruct-2507 in 0.84-0.85 s against 1.76-1.77 and 1.95, Qwen3-8B in
  1.17-1.18 s against 3.14-4.55 and 3.54-3.61 (2.7-3.9x faster than packing again; 2.1-3.9x across the three), its
  peak 0.56 GB below the `mma` save's (14.34 GB against 14.90)
  ([benchmarks/gpu/rtx4080s-rust-2026-09-28](benchmarks/gpu/rtx4080s-rust-2026-09-28)).
- glyd.json holds the sha256 of every tensor saved as it is too (its `tensors`: the norms, biases, an embedding or
  output layer not packed), and verify checks them: `python -m glyd.gpu verify`, `from_pretrained(verify=True)` and
  `glyd verify` check every tensor against a pack's or one of those sha256, and each pack's tensors against their own,
  so a byte changed outside the packs, bytes appended to a shard or a renamed member fails them. Both savers write it
  alike; glyd 0.24 and before load such a save and ignore it. `verify` requires the map where the save's format or
  glyd says it is there (glyd-v3, and a save of glyd 0.25 on); a save of glyd 0.24 or before verifies as it did, its
  other tensors counted unchecked.
- `glyd pack MODEL OUT` and `glyd verify PATH` in the Rust CLI: a bf16 checkpoint (a directory, or a repo in the local
  Hugging Face cache) packed on the CPU and saved as glyd-v1 (glyd-v2 with a mixture of experts' packs, glyd-v3 in the
  12-bit layout) with no Python, PyTorch or GPU, byte for byte as `python -m glyd.gpu pack` saves it.
  - Every file of Qwen3-0.6B, 1.7B, 4B-Instruct-2507 and 8B and of granite-3.1-3b-a800m-instruct is Python's in both
    layouts (their sha256; glyd.json, the shards, the index; three rounds each), each pack decoded back and checked as
    it is made, and each Rust save verified by `glyd verify` on the CPU and the GPU and by `python -m glyd.gpu
    verify`.
  - On the AWS dev machine (a g6.4xlarge: 16 vCPUs of an AMD EPYC 7R13, an NVIDIA L4), 16 threads, three rounds each,
    `glyd pack` takes 18.5-23.0 s in `mma` and 22.8-24.6 s in `mma12` for Qwen3-8B's 16.4 GB (at the pace of the disk
    its shards were written to: 3.2-6.4 of the CPUs busy). About 15 GB of memory at most for a model of several
    shards; Qwen3-8B measured 11.4-13.6 GB peak RSS on 16 threads.
  - `glyd verify` checks a save as `python -m glyd.gpu verify` does, its packs decoded on the CPU or (`--device
    cuda:0`) on the GPU (Qwen3-8B's 253 packed tensors and 146 saved as they are in 11.6-11.8 s in `mma`, 8.8-9.0 s in
    `mma12`, on 16 threads) ([benchmarks/gpu/l4-rust-2026-09-29](benchmarks/gpu/l4-rust-2026-09-29)).
  - The families are written out as transformers 5.17 holds them: Qwen3, Qwen2, Llama, Mistral, Granite and GraniteMoe
    for now (tiny random checkpoints of each family save the same bytes too, both layouts), anything else refused with
    Python's command.
  - The commands are the `glyd-gpu` program's, under the Business Source License as the rest of the GPU code, which
    the glyd CLI runs (it ships beside glyd; a file named `pack` or `verify` is compressed as `./pack`).
- The `glyd-gpu` crate: Rust over the GPU library's C API, the library loaded at run time and refused where its API
  version is not the crate's. Each function is typed, device pointers and streams are the caller's, errors are
  `Result`, and it has no dependency but sha2 and links nothing at build time. Its examples decode a saved model's
  packs on the GPU against the bf16 checkpoint, bit for bit (`unpack.rs`, the C example in Rust), and multiply by
  `linear` (`linear.rs`); its `pack` module packs a matrix in either layout on the CPU, byte for byte as glyd.gpu's
  `pack_mma` and `pack_mma12` do on the GPU.
- The library now chooses which code a product for M tokens takes on a GPU, as glyd.gpu 0.24 chose it (a check against
  0.24's rule on eleven GPU codes, 0-5000 tokens, both layouts): `glyd_gpu_mma_route` and `glyd_gpu_mma12_route` give
  it (and the last token count that takes it).
  - `GLYD_WG_MIN`, `GLYD_WG_MAX`, `GLYD_MID_MIN` and `GLYD_DEC_MIN` (any GPU's 12-bit prompts) move the token counts
    at which a GPU changes code. They are read once a process, at the library's first use (when the first model is
    loaded or compressed; the prebuilt library and the JIT build each at their own): set them in the environment
    before that. A later change has no effect, nor has assigning glyd.gpu.model's `WG_MIN`, `WG_MAX`, `MID_MIN` or
    `DEC_MIN`, or a GLinear's `dec` or `mid`, which are gone (`GLYD_AHEAD_MIN` is read at import as before, and a
    GLinear's `ahead` can still be set, then `lin.step = lin._step()`). A value that is not a whole number fails the
    import of glyd.gpu.model, as it did at `int()` (the library alone takes it as unset).
  - A GPU's code is its compute capability plus a class where the name tells GPUs apart (`GLYD_GPU_GEFORCE`;
    `GLYD_GPU_A10`, an A10 and not an A10G, A40 or A6000).
  - `glyd_gpu_mma_linear` and `glyd_gpu_mma12_linear` run a route's kernel (where glyd decodes the matrix for cuBLAS,
    the prompt kernel, on every GPU; where K is not a multiple of 64, past 64 tokens (12-bit: also from `GLYD_DEC_MIN`
    tokens where that is lower), they refuse those routes with `cudaErrorNotSupported`: decode it there for a GEMM of
    your own; the Hopper route's done counters are at least 1024, as `glyd_gpu_mma12_gemm_wg`'s). The glyd package's
    Linears take their routes from the library and multiply by `linear` in their one C call, so every caller routes
    alike.
  - C API version 5 (4 with the 12-bit layout before this release: builds of main alone, refused). The same bits
    (check_capi on an RTX 4080 SUPER: 6975 calls through both hosts, bit for bit, and 220044 routes as 0.24's rule)
    and the same speed (`generate()` eager, before the merge with 0.24: main's package and library and these in turn,
    four rounds, RTX 4080 SUPER: Qwen3-1.7B and Qwen3-4B-Instruct-2507 at 1, 8 and 32 sequences in both layouts, each
    round -1.1% to +1.3% of main's, their means -0.3% to +0.5%).

## v0.24.0 — 2026-09-28

- `generate()` on a model from `glyd.from_pretrained` or `glyd.gpu.compress` runs compiled by default on PyTorch
  2.13.0 or later (measured on 2.14; below it, a 2.13 pre-release included, it stays eager, as in 0.23), as
  `generate(..., cache_implementation="static")` asks transformers to run it (a static cache, the forward under
  `torch.compile` with CUDA graphs): a step's host time goes. Tokens/s generating 128 tokens at 1 / 8 sequences on an
  RTX 4080 SUPER, plain `generate()`, each in a process of its own: Qwen3-1.7B 184.6 / 1260 (was 96.6 / 772; asked for
  with `cache_implementation="static"` 184.9 / 1260), Qwen3-4B-Instruct-2507 94.3 / 610 (was 75.1 / 563), Qwen3-8B
  55.3 / 386 (was 48.6 / 365), granite-3.1-3b-a800m-instruct 232.3 / 1547 (was 90.3 / 699).
  - The first call compiles: Qwen3-8B's took 17.5 s with PyTorch's compile caches empty, 6.7 s in a later process.
    Warm up with one short `generate()` before serving (a streamer's consumer waits through it).
  - Greedy tokens compiled can differ from 0.23's eager loop's, as a compiled bf16 model's can from its eager ones
    (the first 8 of 32 the same on Qwen3-0.6B, 17 on Qwen3-1.7B, 32 on granite-3.1-3b-a800m-instruct: check_api). In
    the default mode they can also vary within a process, between calls whose cache sizes compile differently
    (Qwen3-1.7B's first compiled call and its later ones, after a longer cache, shared 13 of 32 in one run of
    check_api: benchmarks/gpu/rtx4080s-fastloop-2026-09-28/checks-merge-6e17b3f). `exact=True` is never compiled and
    stays bit-identical to bf16.
  - `compile=False` (`from_pretrained`, `compress`) or `GLYD_COMPILE=0` runs it eager, as before; so do `exact=True`
    (its tokens are bf16's eager ones), a family transformers does not compile whole (its `_can_compile_fullgraph`), a
    model over several GPUs, and a transformers whose generation helpers are not as 5.17 has them (one warning at the
    load).
  - Only greedy and sampled calls compile: a call runs as transformers runs it if it uses several beams, an assistant
    or another assisted mode (prompt lookup, early exit, `use_mtp`), its own cache or a `cache_implementation`,
    `use_cache=False`, `return_dict_in_generate`, attentions or hidden states, `custom_generate`, or
    `disable_compile=True` (one call eager).
  - A call whose static cache would hold more positions in all (its sequences times the prompt and `max_new_tokens`,
    or `max_cache_len` where longer) than 1280 on a GeForce card and 2048 on another runs eager too;
    `GLYD_COMPILE_MAX` sets that limit.
  - Where transformers 5.17's static cache fails (bf16's too) it runs eager from the start: Llama 4, and a model with
    multi-head latent attention whose config has fewer key/value heads than heads (tiny DeepSeek V2, V3, Kimi Linear
    and AXK1 test models; the released checkpoints compile). A call whose forward fails to compile anyway runs again
    eager from its start, and so do the model's later calls, with one warning; any other error, out of memory
    included, is the call's own, and the next call compiles.
  - Several models compile in one process: ten Qwen3-0.6B models one after another all compiled, the second to tenth
    at 296.5-301.3 tokens/s against 99.6 eager. A model that has generated compiled is freed at `del`, as an eager
    one.
- Prompts on an A10 (`exact=True`'s excepted) are faster. Qwen3-8B, one forward pass, over bf16's time at 1024 / 2048
  / 4096 tokens: +10.0 / +5.2 / +2.6% (were +30.3 / +38.8 / +50.9%); shorter prompts as before (+2.2% at 128, +15.8%
  at 512). Qwen3-8B's working memory there is 0.40 GB (was 0.27). The A10G (its prompts at most +5.3% over bf16's to
  4096 tokens) and the L4, L40S and RTX 6000 Ada keep their previous behavior until measured.
- Prompts on Hopper are faster. On an H100 SXM (benchmarks/gpu/h100-hopper2-val-2026-09-28) Qwen3-8B's decoder layer
  (q, k, v and gate, up merged) takes 1.16 / 1.24 / 1.43 / 1.38x cuBLAS's time at 129 / 256 / 512 / 1024 tokens, and
  one forward pass over 1024 tokens (`gpu/e2e.py --prefill --merge`) 45.0 ms against bf16's 36.9; longer prompts as
  before. Before, in an earlier run (benchmarks/gpu/h100-hopper2-2026-09-28), Qwen3-8B's layer took 1.31 / 1.33 / 1.55
  / 1.64x there and its pass 48.4 ms (bf16 36.4).
  - A layer still takes more than cuBLAS's time (`gpu/README.md`).
  - Some prompt outputs differ from before in their last bits.
  - Generation steps took as long as before in the second run's CUDA 13 libraries (a median 0.0% apart, 1.1% less to
    2.2% more).
  - `GLYD_WG_MAX` sets the longest prompt that takes this path.
- On Hopper, the CUDA 12 library's (`libglyd_gpu_cuda12.so`, built with CUDA 12.8; the wheels load it for PyTorch
  built for CUDA 12) 12-bit products, the step products of v0.22.0 and v0.23.0 too, were slower than the CUDA 13
  library's; fixed. In the second run's libraries (on an H100 SXM, benchmarks/gpu/h100-hopper2-cu12-2026-09-28), the
  CUDA 12 library's products (Qwen3-8B's four and Qwen3-32B's o and gate_up at 17-1024 tokens) took a median 4% less
  time than before, up to 9%, Qwen3-8B's layer 2-8% less (1.58x cuBLAS's time at 1024 tokens before, 1.45x with the
  fix alone), as fast as the CUDA 13 library's (a median 0.3% apart); the CUDA 13 library's took as long as before (a
  median 0.2% apart), and every output was the same, bit for bit. As committed, the CUDA 12 library's Qwen3-8B layer
  takes 0.94-1.42x cuBLAS's time at 17-1024 tokens, within 0.8% of the CUDA 13 library's
  (benchmarks/gpu/h100-hopper2-val-2026-09-28).
- Validated as committed on an H100 SXM, with the library built for CUDA 12.8 and for CUDA 13.0
  (benchmarks/gpu/h100-hopper2-val-2026-09-28): the full self-test passed through both; the two libraries' 342 outputs
  of the Hopper path on the self-test's matrices (1-2100 tokens) are the same, bit for bit; and `gpu/e2e.py --exact`
  gives bf16's logits bit for bit through both, 8 of 8 tokens.
- `GLYD_DEC_MIN` (the prompt length from which the 12-bit layout's prompts take the long-prompt path) now applies on
  any GPU where it is set; unset, an A100 keeps its default and elsewhere there is none.
- The C API is version 3: `glyd_gpu_mma12_gemm_wg` takes at least 1024 done counters (as many as O / 64 where that is
  more); the package's calls always gave it that many.

## v0.23.0 — 2026-09-28

- Prompts on GeForce Ada (RTX 40) are faster, with the same bits. On an RTX 4080 SUPER a Qwen3-1.7B, 4B or 8B layer's
  products take 1.7-4.3% less time in `mma12` at 256-4096 tokens (Qwen3-4B-Instruct-2507's 1.03-1.04x cuBLAS's at
  512-4096, were 1.06-1.08x) and about 1-2% less in `mma`.
  - One forward pass (`gpu/e2e.py --prefill --merge`), `mma12`, Qwen3-4B-Instruct-2507 at 256 / 384 / 512 / 640 / 768
    tokens: 28.3 / 40.8 / 50.9 / 64.2 / 75.2 ms against bf16's 28.1 / 39.5 / 49.1 / 62.7 / 73.0 (were 28.9 / 41.9 /
    51.8 / 65.8 / 76.6); Qwen3-1.7B at 384 / 640 / 1024 / 1536: 18.6 / 26.8 / 42.5 / 63.6 against 18.7 / 25.9 / 42.3 /
    63.0 (were 19.2 / 27.8 / 43.5 / 67.8).
  - Generation to 64 sequences is unchanged; larger batches are faster (the same bits): at 128 sequences
    Qwen3-4B-Instruct-2507 makes 5069 tokens/s in `mma12` (were 4977; bf16 4702) and 4971 in `mma` (were 4950),
    Qwen3-1.7B 8845 and 8384 (were 8699 and 8368; bf16 8452).
- The GPU kernels as a library of their own, for engines in C, C++, Rust or any language with a C FFI, with no Python
  or PyTorch: every release carries `glyd-gpu-TAG-linux-ARCH-cudaN.tar.gz` for x86_64 and aarch64, CUDA 12 and 13 (the
  library, its header, the example below, `gpu/LICENSE` and a README with the example's build line), each with its
  `.sha256`. `gpu/glyd_gpu.h` declares the C API: its 37 functions, `GLYD_GPU_API_VERSION` (2), the arrays of each
  packed layout, the workspace queries, the stream and the return codes. `gpu/examples/unpack.c` reads a matrix of a
  model saved by `glyd.save_pretrained`, decodes it on the GPU with the library and checks it against the bf16
  checkpoint: on an RTX 4080 SUPER every one of Qwen3-0.6B's 112 packs (its 196 Linears, q, k, v and gate, up merged)
  decodes to the checkpoint's bits.

## v0.22.0 — 2026-09-28

- Prompts on Hopper are faster. On an H100 PCIe (`gpu/e2e.py --prefill --merge`), Qwen3-32B's prompts of 129 / 256 /
  384 / 512 tokens take 63.1 / 79.7 / 118.3 / 141.0 ms against bf16's 58.6 / 70.3 / 89.3 / 113.1 (were 131.1 / 142.1 /
  165.3 / 189.8), Qwen3-8B's of 384 / 512 tokens 33.2 / 39.2 against 25.9 / 32.6 (were 41.6 / 47.7); Qwen3-8B's pass
  at 129-256 tokens is mostly the host's launches, 22.3-28.7 ms in four runs against bf16's 22.7-51.5 (was 33.4-36.7).
  A layer's products take 1.12-1.97x cuBLAS's time at 129-512 tokens (weights read from memory). `GLYD_WG_MAX` sets
  the longest prompt that takes this path.
- Batched steps on Hopper are faster. On an H100 PCIe (`gpu/e2e.py --merge --profile`), a step's GPU time at 1 / 8 /
  32 / 64 sequences is 11.13 / 12.32 / 13.48 / 14.64 ms for Qwen3-8B against bf16's 12.30 / 13.34 / 14.57 / 15.66
  (were 11.24 / 12.45 / 15.55 / 17.57), 34.65 / 37.34 / 41.24 / 44.41 for Qwen3-32B against 42.44 / 44.40 / 47.10 /
  49.56 (were 34.75 / 37.48 / 44.97 / 49.84). A layer's products (weights read from memory) take 0.85x / 0.86x / 0.96x
  / 1.05x cuBLAS's time at 32 / 64 / 96 / 128 tokens for Qwen3-8B (were 0.92x / 1.00x / 1.20x / 1.20x), 0.78x / 0.81x
  / 0.95x / 1.08x for Qwen3-32B. Small steps are faster for some layers (Qwen3-8B's gate, up and down in layers 1-3):
  210 us at 8 tokens against 242-269 on an H100 PCIe, 2-3% faster on an RTX 4080 SUPER, the others as before; outputs
  bit for bit as before.
- The prebuilt library carries native Blackwell code (sm_100, sm_120) where nvcc has it (CUDA 12.8 on:
  `gpu/build_lib.sh` builds without it with an older nvcc). The Hopper code needs a build with sm_90a: one without it
  now traps on an H100, where it returned its output untouched; `GLYD_GPU_ARCH=sm_90` builds sm_90a.
  `glyd_gpu_mma12_gemm_wg` and its workspace query return cudaErrorInvalidValue for O under 64 (O = 0 returned
  success, launching nothing).
- Short prompts on GeForce Ada are faster. On an RTX 4080 SUPER (`gpu/e2e.py --prefill --merge`), Qwen3-1.7B's prompts
  of 128 / 256 / 512 tokens take 10.3 / 14.6 / 23.8 ms in `mma` and 10.2 / 14.5 / 23.7 in `mma12` against bf16's 10.8
  / 14.0 / 24.3 (0.21.0: 11.4 / 15.8 / 25.4 and 11.4 / 15.4 / 24.7), Qwen3-4B-Instruct-2507's 128 / 256 / 512 tokens
  19.4 / 29.3 / 52.6 and 19.2 / 28.7 / 51.5 against 20.7 / 28.0 / 49.1 (were 19.7 / 29.9 / 53.3 and 18.6 / 29.3 /
  52.0); at 384 tokens Qwen3-1.7B's 20.1 / 19.2 against 18.7 (were 23.9 / 23.2), Qwen3-4B's 44.4 / 41.7 against 39.5
  (were 50.2 / 49.3); the time to the first token with them (Qwen3-1.7B at 128 tokens 11.6 / 11.8 ms against 13.0 /
  12.8); generation as before. The C API's `glyd_gpu_mma_gemm_big` and `glyd_gpu_mma12_gemm_big` take a product's done
  counters, and `glyd_gpu_api_version` tells the C API's version (2; the package refuses a library of another).
- Products on two streams of one GPU at once no longer share done counters (a set a stream, as the workspace): a small
  product's outputs could come out wrong that way.
- Long prompts on GeForce Ada within 0.2-0.7% of bf16's time from 2048 tokens, 1.5-2.9% at 1024 (were 5-10% behind).
  On an RTX 4080 SUPER (`gpu/e2e.py --prefill --merge`), Qwen3-4B-Instruct-2507's prompts of 1024 / 2048 / 4096 tokens
  take 97.5 / 199.5 / 447.5 ms in `mma` against bf16's 96.1 / 198.3 / 445.4 (were 102.8 / 211.5 / 476.5), Qwen3-1.7B's
  43.3 / 86.8 / 186.0 against 42.1 / 86.6 / 185.3 (were 45.9 / 91.5 / 190.1), Qwen3-8B's 175.2 / 345.1 / 767.6 (were
  185.6 / 370.8 / 811.3); the time to the first token with them; generation as before. With `exact=True` the same
  path, the logits bf16's bit for bit. This long-prompt path is off on an H100, L4, L40S and RTX 6000 Ada until
  measured (`GLYD_AHEAD_MIN=513` turns it on there); on an A100 it is off, as measured: it was slower there.
- On an A100, batched steps and prompts are faster in `mma12`. On an A100-SXM4-40GB (`gpu/e2e.py --merge --fused
  --profile 16`), Qwen3-8B's GPU time a step at 32 / 64 / 128 sequences is 18.54 / 21.05 / 28.17 ms against bf16's
  21.12 / 21.13 / 25.71 (was 19.14 / 21.69 / 29.45), Qwen3-14B's 28.70 / 31.81 / 42.41 against 32.89 / 36.01 / 41.15
  (was 29.24 / 32.95 / 49.23); Qwen3-8B generates 2993.6 tokens/s at 128 sequences against bf16's 2997.4 (was 2747.0).
  Qwen3-8B's prompts of 128 / 512 / 1024 / 2048 / 4096 tokens (`--prefill`) take 40.9 / 64.5 / 112.0 / 195.7 / 368.2
  ms against bf16's 41.0 / 48.4 / 90.1 / 174.3 / 347.9 (were 44.9 / 68.3 / 120.7 / 237.1 / 489.2), Qwen3-14B's 512 /
  1024 / 2048 / 4096 tokens 111.7 / 198.6 / 347.5 / 653.7 against 82.7 / 151.2 / 291.1 / 584.6 (were 113.1 / 207.3 /
  416.6 / 855.4). `GLYD_DEC_MIN` sets the prompt length from which the 12-bit layout's prompts take the long-prompt
  path.
- `glyd.save_pretrained` saves a mixture of experts: glyd-v1 holds each layer's experts as one pack, and `glyd.json`
  the sha256 of each weight as the model holds it; such a checkpoint's format is glyd-v2, which glyd 0.21 refuses (a
  dense model's stays glyd-v1). `from_pretrained(path)` loads the packs as saved (the 12-bit layout packed again from
  them), `verify=True` checks every tensor, and `python -m glyd.gpu pack` and `verify` take one. On an RTX 4080 SUPER,
  granite-3.1-3b-a800m saves in 7.4 s to 4.66 GB of safetensors (6.60 GB in bf16) and loads from them in 0.4 s (3.4 s
  verified; 3.9 s from its bf16 checkpoint), its logits bit for bit the model packed as it loaded.
- Every mixture-of-experts family of transformers 5.17 packs its experts: the 54 whose Experts modules transformers
  runs through an experts implementation (run by `glyd`), and Llama 4, DBRX, Aria, JetMoE (its attention experts too),
  Step 3.7 and LongCat-Flash, each one op under `torch.compile` (but JetMoE, whose router calls `.tolist()`, as bf16's
  does not compile); Switch Transformers' and NLLB-MoE's experts are Linears, packed as such. Llama 4's experts stayed
  bf16 before: on an RTX 4080 SUPER a Scout MoE block at its real sizes (hidden 5120, 16 experts of 8192) takes 0.66
  ms at one token against bf16's 6.17, 1.91 against 6.26 at 8 and 6.40 against 23.4 at 512, its experts 2.70 GB
  against 4.03, exact bit for bit. `bindings/python/test_gpu.py` builds each family as a tiny model on the GPU: its
  experts packed, its logits as near fp32's as bf16's, exact bit for bit, saved and loaded in both layouts. Fixed
  along the way: models that failed before (Llama 4's embedding device, Gemma 4's pad row, HunYuan V4's output layer
  in fp32) and a model with packed experts that held reference cycles when let go of.
- `best_layout()` takes a mixture of experts into account: `mma` on an A10 as on Ada (on an A10 1-6% less GPU time a
  step than `mma12`, on an RTX 4080 SUPER 6-7%, and 10-11% smaller); `mma12` on an A100 and an H100.
- `gpu/sizes.py` counts granite's and Mixtral's checkpoint names for their experts (granite-3.1-3b-a800m: 3.22 B
  weights, was 0.20 B); `gpu/e2e.py` frees the Glyd model before bf16's profile (Qwen3-30B-A3B ran out of memory there
  on an H100).

## v0.21.0 — 2026-09-27

- `pip install "glyd[gpu]"`: the Linux wheels (x86_64 and aarch64, manylinux_2_28) carry the GPU library built for
  CUDA 12.8 and 13.0, `libglyd_gpu_cuda12.so` and `libglyd_gpu_cuda13.so`, the one for PyTorch's CUDA taken; no
  compiler and no checkout. The extra installs PyTorch 2.5+, transformers 5.17+, accelerate, safetensors and
  huggingface_hub
  ([bindings/python](bindings/python/README.md#on-the-gpu-a-models-weights-held-compressed-bit-for-bit)).
- `glyd.from_pretrained("Qwen/Qwen3-8B")`: transformers loads the checkpoint and every Linear's weight is packed on
  the GPU as it arrives (a quantizer registered as `glyd`), in `best_layout()`'s layout for the GPU, q, k, v and gate,
  up as one product each. On an RTX 4080 SUPER, Qwen3-0.6B's logits are nearer the fp32 model's than bf16's are (mean
  |difference| 0.030 against 0.041), Qwen3-1.7B's as near (0.034 against 0.032).
- `glyd.from_pretrained` packs a mixture of experts (OLMoE, granite MoE, Qwen3-MoE, Qwen3-Next, Gemma 4, GLM-4.5,
  Mixtral, gpt-oss ...), which stayed bf16 before; the experts run through `glyd`, an experts implementation
  registered with transformers.
  - On an RTX 4080 SUPER (`gpu/e2e.py --from-pretrained --baseline --prompts --merge --profile --prefill`),
    granite-3.1-3b-a800m holds 4.61 GB against 6.60 GB in bf16 and generates 90.0 tokens/s at one sequence against
    bf16's 71.1 and 600.9 at eight different prompts against 195.6 (a step's GPU time 5.0 ms against 6.8, and 9.5
    against 39.4); OLMoE-1B-7B, measured before the eager speedup below, holds 9.28 GB against 13.84 and generates
    135.6 against 99.1 and 607.9 against 142.1 (4.3 ms against 8.8, and 11.8 against 55.7). Prompts of 16 to 2048
    tokens take less time than bf16's (2048 tokens: granite 91.2 ms against 100.8, OLMoE 98.7 against 110.5).
  - Compiled (`generate(..., cache_implementation="static")` or `torch.compile(model.forward, mode="reduce-overhead",
    fullgraph=True)`), a packed Experts module is one op of the graph (`glyd::experts`), no graph break: granite
    generates 225.1 tokens/s at one sequence against bf16's 170.0 compiled the same way, and 909.9 at eight prompts
    against 175.2 (`e2e.py --compile`).
  - With `exact=True` the logits are bf16's bit for bit at every step (both models, one sequence and eight different
    prompts, 16 steps).
  - glyd-v1 (`save_pretrained`) holds no packed experts yet, and a model with them can't be copied or pickled
    (`copy.deepcopy`, `torch.save`): load it again.
- `gpu/e2e.py` takes every timing before its first profile (`--profile`): a profiler session slows each CUDA launch
  after it for the rest of the process, and Glyd, timed after bf16's profile, lost some 20% of its tokens/s
  (granite-3.1-3b-a800m at one sequence on an RTX 4080 SUPER: 68.6 against 85.4 without it); bf16's profile now runs
  last, on the model loaded again. `--prompts` generates for different prompts, not copies of one; `--from-pretrained`
  times the model `glyd.from_pretrained` loads; `--prefill` draws its tokens within the model's vocabulary.
- `exact=True`: every product multiplies as `nn.Linear` does, so the logits are bf16's bit for bit (Qwen3-0.6B and
  1.7B, 32 of 32 tokens as bf16's; `e2e.py --exact` the same for the scripts).
- `glyd.save_pretrained(model, path)` writes the glyd-v1 format (the packs as safetensors, `glyd.json` with every
  tensor's sha256), which `from_pretrained(path)` loads packed (Qwen3-1.7B in 2.52 GB of safetensors); `verify=True`
  decodes every tensor and checks it. `glyd.fit("Qwen/Qwen3-32B", gpu="48GB")` answers from the config and the
  checkpoint's metadata, the measured sizes where there are some; `python -m glyd.gpu fit|pack|verify`.
- The GPU code behind a C API (`gpu/build_lib.sh`), called through ctypes: Qwen3-8B generates 48.4 tokens/s at one
  sequence through the library as through a local build of the extension (363.6 and 363.4 at eight); on models under
  2B, 3-4% fewer.
- Compiled: `model.generate(..., cache_implementation="static")` (transformers' compiled forward) and
  `torch.compile(model.forward, mode="reduce-overhead", fullgraph=True)` take every GLinear and GEmbedding as one op
  of the graph (`glyd::linear`, `glyd::embedding`), with no graph break: on an RTX 4080 SUPER Qwen3-1.7B generates
  187.8 tokens/s at one sequence against bf16's 151.9 compiled the same way (1282 against 1020 at eight),
  Qwen3-4B-Instruct-2507 95.2 against 73.9, Qwen3-8B 55.6.
  - Eager `generate()` is faster than bf16's where the host is the bottleneck too: a step's product takes 4.7 us of
    host time against `F.linear`'s 5.4 (8.7 before), a Qwen3-1.7B layer 295 us against bf16's 322 (344 before),
    Qwen3-1.7B 98.3 tokens/s against 88.9 (86.8 before), Qwen3-4B-Instruct-2507 75.7 against 61.5.
  - On a server's CPU too (AWS g5.2xlarge, an A10G, users' path: the wheel installed, `generate()` a fresh process
    each): Qwen3-8B 26.1 tokens/s at one sequence against bf16's 23.0 and 201.1 against 182.3 at eight, compiled 37.1
    against 27.1 and 256.5 against 197.5; Qwen3-4B-Instruct-2507 compiled 58.3 against 45.8; granite-3.1-3b-a800m (a
    mixture of experts) 31.4 against 25.3.
- On an A100, batched generation steps are faster (compute capability 8.0 only): Qwen3-8B's layer at 17-64 tokens
  takes 0.87-0.98x cuBLAS's GPU time (was 0.96-1.32x), Qwen3-32B's 0.79-0.87x; a Qwen3-8B step at 32 sequences 19.79
  ms against bf16's 20.82 (was 21.27), at 64 21.80 against 21.67 (was 25.96). Every other GPU is unchanged, bit for
  bit ([benchmarks/gpu/a100-mid-2026-09-27](benchmarks/gpu/a100-mid-2026-09-27)).
- `glyd.save_pretrained` copies the source's tokenizer files once and their content only: the Hub's cache keeps them
  read-only, and `tokenizer.model`, which two patterns match, failed on its second copy (Mistral 7B).
  `gpu/check_models.py`: each model against bf16 and the fp32 model over eight prompts, exact mode and save/verify;
  nine dense models from Qwen3-0.6B to Llama 3.1 8B pass on an RTX 4080 SUPER.
- The PyPI page leads with the models on the GPU (`pip install "glyd[gpu]"`, `from_pretrained`), with the project's
  links, keywords and classifiers.
- Blackwell, measured on an RTX PRO 6000 Blackwell Server Edition (compute capability 12.0, AWS g7e) with the wheel's
  library as it ships (compiled by the driver): `gpu/check_api.py` passes (dense, compiled, mixture of experts);
  Qwen3-8B's logits against the fp32 model 0.0509 (bf16's 0.0517), `exact=True` bit for bit; `generate()` 53.0
  tokens/s at one sequence against bf16's 50.0, compiled 93.0 against 75.9; a step's GPU time 11.22 ms against 13.42
  at one sequence, 16.34 against 16.35 at 64. Prompts are slower there (512 tokens 41.2 ms against 33.3, 2048 tokens
  130.5 against 103.2).
- Homebrew installs the release's binaries on Apple silicon and Linux (x86_64, arm64) in seconds; an Intel Mac and
  `--HEAD` build from source. `scripts/bump_formula.py` points the formula at a release.

## v0.20.0 — 2026-09-27

- The Python package on PyPI: `pip install glyd` (wheels for Linux x86_64 and aarch64 and macOS arm64), published from
  the release workflow by trusted publishing.
- Nine more open models measured, nineteen in all: GLM-4.5-Air, Llama 4 Scout, Qwen3-Next 80B-A3B, Muse Glimmer 30B,
  Qwen3.8 27B, Gemma 4 26B-A4B, Gemma 3 12B, Qwen3 4B 2507 and Llama 3.2 3B, every projection's matrix 32.2-33.0%
  smaller in `mma`, bit for bit. `sizes.py` counts a layer's experts kept as one tensor (Gemma 4, Llama 4) a matrix an
  expert, and every projection (the linear-attention inputs of Qwen3-Next and Qwen3.8); `e2e.py` runs Gemma 3 and 4,
  Qwen3.5-style linear-attention layers and checkpoints that load only with their vision tower. Qwen3.8 27B, the
  highest-scoring open model that fits one GPU, uses 41,071 MiB with Glyd against bf16's 51,771 (under a 48 GB card's
  49,140), perplexity 15.1941 against 15.1946, MMLU answers as bf16's on 99.67% of 300
  ([gpu/](gpu/README.md#popular-models)).
- On Hopper, batched steps from the 12-bit layout (`mma12`) are faster ([gpu/](gpu/README.md)): the same result every
  run. On an H100 SXM, Qwen3-32B's MLP matrices at 32 and 64 tokens take 83 and 92 us against cuBLAS's 90-96 (the
  kernel before 105-140); at 128 tokens 121-124 against 98-99. Small matrices still cost more than cuBLAS's, so end to
  end 32 and 64 sequences take 37.71 and 43.04 ms of GPU time a step against bf16's 32.44 and 35.50 (Qwen3-32B, 25%
  less memory); one sequence 26.14 against 28.23. `e2e.py --profile` measures every `--batch` size.
- Steps on Hopper faster again: with q, k, v and gate, up as one product each (`e2e.py --merge`, bf16 alike),
  Qwen3-32B on an H100 takes 24.50 / 26.75 / 33.46 / 37.35 ms of GPU time a token at 1 / 8 / 32 / 64 sequences against
  bf16's 27.90 / 29.78 / 31.44 / 33.52.
- The layouts measured on an RTX 4080 SUPER, an A10, an A100 and an H100
  ([gpu/](gpu/README.md#which-layout-on-which-gpu)); `best_layout()` and `e2e.py --format auto` take the faster for
  the GPU (`mma` on Ada and wherever only it fits). Batched steps on GDDR Ampere and Ada take a new path.
- Side by side with DFloat11 and ZipServ ([README](README.md#related-work)).

## v0.19.0 — 2026-09-26

- A second GPU layout, `mma12` (the 12-bit layout): 12.04 bits a weight, 25% under bf16, bit for bit, and the faster
  one on an H100. On an H100 SXM, **Qwen3-32B in 49.23 GB at 26.39 ms of GPU time a token against bf16's 65.52 GB and
  28.22 ms** (`mma`: 44.45 GB, 40.58 ms); Qwen2.5-7B 7.35 ms against 7.47; the products at 1-16 tokens 1.1-1.2x faster
  than cuBLAS's (Qwen3-32B's MLP at one token: 75-79 us against 86-90); MMLU 78.1% (bf16 78.3%). On an RTX 4080 SUPER,
  where memory is the limit, `mma` stays the faster at 1-32 sequences and `mma12` leads at 64 (2,455.9 tokens/s
  against 2,244.7; bf16 2,160.0). `pack_mma12`; `mma_gemm`, `mma_gemm_big` and `mma_unpack` take either layout;
  `e2e.py --format mma12` ([gpu/](gpu/README.md)).

## v0.18.0 — 2026-09-26

- The KV cache compressed in GPU memory ([gpu/kv.py](gpu/kv.py)), bit for bit: `GlydKVCache(config)` for a Hugging
  Face model; with `fused=True` a step of one new token a sequence runs `attn_decode`, attention straight from the
  compressed cache. Qwen2.5-7B-Instruct on an RTX 4080 SUPER: **the cache 31% smaller** (16K tokens: 651 MB for 947),
  peak memory below the plain cache's, a step as fast (21.7 ms against 21.6 at 16K; 19.2 against 18.3 at 1K); decoded,
  the cache is the plain one's bit for bit (the same tokens); through `attn_decode`, 256 tokens fed one at a time give
  perplexity 2.4778 against 2.4809 (16K).
- Larger models on rented GPUs, bf16 and Glyd in the same runs, MMLU on 1,000 questions
  ([gpu/README.md](gpu/README.md#larger-models)): **Qwen3-32B on one 48 GB RTX A6000** (44.45 GB; bf16 65.52 GB across
  two) at 1.24-1.28x bf16's tokens/s for 1-8 sequences, MMLU 78.0% (bf16 78.5%); **Qwen2.5-72B on three** (97.80 GB;
  bf16 145.41 GB across four) at 1.40-1.42x, MMLU 81.8% (81.9%); on an H100 SXM Qwen3-32B in 44.45 GB with MMLU 78.2%
  as bf16's, a token taking more GPU time than bf16's (40.6 ms against 28.2).
- The README leads with the AI work: `nvidia-smi` from the runs (`e2e.py --smi`, drawn by `scripts/term_svg.py`), the
  measured limits (about 34% off bf16 weights or KV cache for any lossless code, 18% off FP8, 7% off NVFP4).
- `e2e.py --mmlu N`, `--kv LENGTHS`, `--smi PREFIX`; `mma_cat` appends packs; `gpu_lambda.sh` takes models as
  `[org/]name[:B[:G]]` (side by side on B GPUs, then Glyd alone on G) and follows the run as it goes.

## v0.17.0 — 2026-09-26

- Model weights on the GPU ([gpu/](gpu/README.md)): the `mma` layout is smaller: **10.80 bits a weight over
  Qwen2.5-7B's matrices, 32.5% under bf16** (was 11.25), every tensor bit for bit. Qwen2.5-7B-Instruct on an RTX 4080
  SUPER: 10.61 GB where bf16 takes 15.25 (was 11.05); **1.25-1.32x bf16's tokens/s at 1 to 32 sequences** (one: 55.7,
  bf16 43.4; 32: 1,518.9, bf16 1,153.7), 1.13x at 48, 1.04x at 64; prompts of 16 to 128 tokens 19-29 ms (bf16 24-29),
  256 to 4096 within 5-10%. Perplexity as before (Wikipedia, 64-token windows 17.0052 vs bf16's 17.0015, 512-token
  7.5660 vs 7.5677).
- The GPU extension builds for the GPU it runs on (`sm_90a` on Hopper); `e2e.py --profile N` splits GPU time by
  kernel. `scripts/gpu_lambda.sh` runs `gemm.py` and `e2e.py` on one Lambda Cloud GPU instance launched for the run (a
  time cap, terminated and checked on exit).
- gpu/ is under the Business Source License 1.1 from this release (the store's terms); the codec stays BSD-3-Clause OR
  GPL-2.0.

## v0.16.0 — 2026-09-25

- Model weights on the GPU, several tokens at once ([gpu/](gpu/README.md)): a new layout, `mma` (`pack_mma`), for
  batches of tokens and prompts. Qwen2.5-7B-Instruct on an RTX 4080 SUPER, in 11.05 GB where bf16 takes 15.25:
  **1.23-1.33x bf16's tokens/s at 1 to 48 sequences at once** (one: 55.2 tokens/s, bf16 43.3; 32: 1,528.6, bf16
  1,149.0; the batched product it replaces ran 0.72-0.90x); prompts of up to 128 tokens faster than bf16 (128: 27 ms,
  bf16 29; was 60), 256 to 4096 within 5-9% (4096: 696 ms, bf16 645). The same result every run; perplexity as bf16's
  (Wikipedia, 64-token windows 17.0052 vs 17.0015, 512-token 7.5660 vs 7.5677).
- `gpu/e2e.py`: `--format mma`, `--batch`, `--gpus N` (layers spread over N GPUs; bf16 by accelerate's device map),
  `--ppl`; every kernel runs on its tensors' device and PyTorch's current stream. `gpu/setup_env.sh` builds the
  environment without root (nvcc pinned to PyTorch's CUDA); `scripts/gpu_aws.sh` runs Qwen2.5-32B and 72B on 4x L40S.

## v0.15.0 — 2026-09-25

- Model weights on the GPU ([gpu/](gpu/README.md), Python and CUDA beside the library): a bf16 model's weights held
  compressed in GPU memory and rebuilt there bit for bit, in two formats: dense (10.9 bits a weight) and fast (11.25).
  Qwen2.5-7B-Instruct on an RTX 4080 SUPER (16 GB): **55.1 tokens/s in 11.05 GB** (fast) and **52.0 in 10.60 GB**
  (dense), against bf16's 43.2 in 15.25 GB; the fast format's 128 tokens as bf16's. Prompts of up to 64 tokens take
  35-40 ms (bf16 24-27); 2048 tokens 337 ms (bf16 301).
- PyTorch checkpoints (`torch.save`): the zip's tensor storages go in as byte planes, their element widths read from
  the checkpoint's pickle (a reader for the opcodes `torch.save` writes, no dependency); against a base checkpoint
  (`--base`, the store) each storage the base holds under the same name and size goes in as XOR that storage, where
  that is the cheaper (weights move little between checkpoints, Adam's first moment as much as it holds). Qwen2.5-0.5B
  fine-tuned with AdamW (fp32 weights and both moments, 5.93 GB a checkpoint): 83.2% of its size alone, 77.3% against
  the checkpoint 50 steps before; zstd -19 92.2% (its `--patch-from` stops at 2 GB). The store finds a checkpoint's
  predecessor by its storages' names and sizes.

## v0.14.9 — 2026-09-25

- The store: a family's first object sits at the depth cap only until
  its family first needs it; then it is lifted, stored again against a
  shallower base, in place of every new family starting shallow
  (v0.14.8's rule). The terabyte gate, same corpus and instance
  ([report](docs/codec/benchmarks/store-gate-2026-09-24.md)): **43.61 GB,
  3.52× fewer bytes than zstd -3** (44.35 GB, 3.46× in v0.14.8), 27.2×
  against raw; the English Wikipedia tables 8.67 → 7.94 GB, the kernels
  as in v0.14.8 or smaller. Put 374 MB/s, read-back 486 MB/s (zstd -3's
  346), restore 559 MB/s; all 1,192 objects byte-exact, both reads.
- The store finds a model checkpoint's predecessor: a safetensors
  object's fingerprints are its tensors' names, widths and sizes (it
  shares no bytes with the checkpoint before it). Nine Pythia-410M
  checkpoints (14.6 GB): 5.88 GB in the store, where zstd -19 stores
  7.28 GB and zstd -3 8.63 GB; the last two as deltas of 501 MB, every
  object verified ([report](docs/codec/benchmarks/weights-2026-09-25.md)).
- Reads: the decoder no longer spins while a unit waits for the ones
  ahead of it; the unit that completes the run writes it out. Decompress
  CPU at the plain levels fell by up to 65% on 32 threads (logs `--max`
  3.08 → 1.09 s), wall time unchanged.
- The same bytes on every machine: an input is cut into sixteen units
  whatever the core count (it followed the thread count before, so a
  32-thread machine cut twice as finely as a 16-core one). GitHub
  events at `--ultra` 5.4% smaller on 32 threads; unchanged on 16.
- Noise-level bytes of a small alphabet (a model weight's exponent or
  mantissa plane) are coded as literals alone where the parse's short
  matches would cost more: `--max` on Pythia's exponent plane 171.7 →
  140.1 MB (zstd -19: 143.8), on Qwen2.5's 208.3 → 169.8 MB (171.6).
  Text, logs, SQL and kernel tars come out byte-identical in size. The
  store's dense level (stripes on all cores) too: a stored checkpoint
  752 → 697 MB.
- Model weights: a safetensors file is opened, each tensor of 2-, 4- or
  8-byte elements as byte planes (exponents together, mantissas
  together), the header kept; closed byte for byte. Pythia-410M (fp32,
  1,621 MB) at `-9`: 701 MB in 3.5 s, against zstd -19's 809 MB in 92 s
  and zstd -3's 959 MB; Qwen2.5-0.5B (bf16, 988 MB): 663 MB against
  750 and 769. Reads at 1.1 GB/s.
- Checkpoints against checkpoints: in base mode, a safetensors file
  against one holds each tensor the base has under the same name and
  size as that tensor XOR the base's, in planes. Pythia-410M step 71000
  against step 70000: 612 MB in 4.7 s, where zstd -19 `--patch-from`
  stores 805 MB (the raw delta finds nothing to match); step 143000
  against 142000: 501 MB. Qwen2.5-0.5B-Instruct against its base model:
  558 MB.
- The command line asks for `--base` for a container opened against a
  base (a gzip against a gzip, weights against weights): such a file
  started with the container envelope, so decoding it without that
  check failed.
- The savings calculator re-measured at this code (LZ4, gzip, zstd -3
  and -19, four Glyd levels, decompress CPU per row; the bucket row
  from the v0.14.8 gate): [report](docs/codec/benchmarks/savings-2026-09-24.md).

## v0.14.8 — 2026-09-24

- **At a terabyte: 3.46× fewer bytes than zstd -3** (3.32× in
  v0.14.7). The gate's 1,192 objects, 1.18 TB, put through the store
  into S3 from one 16-vCPU instance next to the bucket
  ([report](docs/codec/benchmarks/store-gate-2026-09-24.md)): 44.35 GB
  stored against zstd -3's 153.5 GB, 26.7× against raw; put at 386
  MB/s (372 in v0.14.7, zstd -3's own put 535); every object read back
  by its own process at 464 MB/s (zstd -3's read-back 348), all 1,192
  byte-exact; the whole bucket restored by one process at
  571 MB/s (603 in v0.14.7), all 1,192 byte-exact. Kernel releases 5.15 at 286×,
  6.1 at 406× (155× in v0.14.7), 6.6 at 377× against raw; hourly
  GitHub events 14.1×. One cost in the release's own rule (below):
  the English Wikipedia tables 19.1× against raw, where v0.14.7 kept
  them at 20.9×.
- **Record mode writes 1.6–1.9× faster, the same bytes.** On the
  Ryzen box, output byte-identical to v0.14.7: the NASA access log on
  one core 151 -> 265 MB/s, on all cores 749 -> 1,186 MB/s; a
  Wikipedia table dump 126 -> 198 and 407 -> 790 MB/s. A dictionary
  column's values are hashed once, and its recency list is kept in
  place, searched eight entries at a time and not at all for a value
  it cannot hold; a time value on the last exact value's date is not
  printed back to be checked; field ranges are 32-bit (a log unit's
  ranges had outweighed its text); a delimited line is split in one
  pass; a SQL dump's rows no longer allocate, and its text is crossed
  a word at a time to the next special byte.
- **Parquet files with snappy or zstd pages are opened**
  (`src/parquet.rs`, `src/resnappy.rs`, `src/rezstd/`): the footer's
  column chunks and page headers are read (thrift's compact protocol,
  no dependency), and every page is written back byte for byte by a
  port of the compressor that wrote it, so the page's raw bytes are
  compressed instead of its LZ tokens: google/snappy 1.2 level 1
  (builds differ in their hash, a multiply or the CRC32C instruction,
  and their table, 2^14 entries up to 1.1.10, 2^15 since 1.2.0), and
  zstd 1.5.2 through 1.5.7 at levels 1 and 3 (the fast and
  double-fast finders and their variants past the window's wrap,
  Huffman literals with the previous block's table, FSE sequence
  tables, the capacity rules, the checksum; 1.5.7's pre-block-splitter
  and its two double-fast rules, 1.5.2's three fast-finder rules;
  1.5.4 and 1.5.6 write what 1.5.5 does) as its library's one-shot
  call writes them and as its command line does: the
  `--single-thread` stream of 128 KB chunks, and the default of 2 MB
  jobs from fresh contexts seeded with the 64 KB before each, so a
  file `zstd` wrote opens too. Checked against zstd's own output on
  the fixtures, on a sweep of 3,500 inputs under every version, level
  and writer, and on 200 MB logs and dumps. The opener finds the
  build that wrote a page and keeps a page no build made (zstd 1.4
  and older, other levels, gzip pages). A container under a frame
  opens in turn: the snappy taxi file inside a `zstd -3` frame,
  52.3 MB, comes to 34.8 MB. A whole zstd frame (a `.zst` object) opens the
  same way, a container under it opened in turn: the NASA access log
  as zstd 1.5.5 wrote it at level 1, 22.3 MB, comes to 8.0 MB at
  `--max` (its records modeled), 1.4 s to write and 0.6 s to read
  back, byte-exact.
  A page's plain values are then modeled so the LZ and entropy stages
  see their structure: fixed-width values as byte planes, integers in
  their unit (microseconds that are whole seconds divided down) and
  as deltas, doubles that are decimals as scaled integers, byte
  arrays as lengths then bytes; dictionary-index pages have their
  runs decoded, written again by a port of Arrow's run-length encoder
  and compared, and the indices laid out as planes of the bytes that
  hold them. Each page takes the cheapest of its candidates or stays
  as it is, judged by the max level's own output, and the level
  blocks stay ahead. A NYC taxi month written by pyarrow 21 with
  snappy, 61.7 MB: 174 of 174 pages reproduced; `--max` 34.8 MB in
  0.5 s on ten cores (1.8 s on one), read back in 94 ms (zstd -3 on
  the file 52.3 MB, zstd -19 49.8; the same table's zstd-page file
  50.3; record mode on the table as CSV 37.0), `--ultra` 32.3 MB,
  every decode byte-exact; the same table's zstd-page file, 50.3 MB
  (pyarrow 14, zstd level 1): `--max` 34.8 MB in 0.5 s, read back in
  0.14 s. A month of for-hire trips, 519 MB with snappy, 1,291 pages,
  more of them ids: `--max` 376.5 MB in 3.4 s (zstd -3 on the file
  473.2), read back in 1.0 s; with zstd pages, 472.8 MB: 376.5 MB in
  2.7 s. Pages compressed with gzip, lz4 and brotli are left as they
  are.
  Files polars and DuckDB write open fully too: polars' snappy pages
  are the Rust `snap` crate's (the multiply's older hash, shifted by
  the table's size, which differs on blocks under 8 KB), and each
  writer's run-length encoder for dictionary indices is ported beside
  Arrow's (polars: repeats of more than eight, literal runs of up to
  8192 values packed in blocks of 32; DuckDB: repeats of four or more,
  bit-packed blocks of 256 written whole), the one that writes a
  page's runs again named in its recipe. A bit-packed run's padding
  (a block's earlier values) is taken as the writers leave it. The
  same taxi month at `--max`: polars' snappy file, 86.9 MB, 51.4 ->
  48.1 MB, its zstd file, 57.8 MB, 50.8 -> 48.1 MB; DuckDB's snappy
  file, 61.1 MB, 36.6 -> 35.0 MB, its zstd file, 45.7 MB, 36.6 ->
  35.0 MB; every decode byte-exact.
- **A new family starts shallow.** An object that starts a family (a
  new major release) takes an ancestor at depth 1 or the chain's root
  as its base, so its versions come back to it at the depth cap; one
  that had landed at the cap itself sent them to the chain's root.
  At the gate, 6.1.1 sat at depth 4 on a 5.15 release and every fifth
  6.1 release was a 26 MB delta of 5.15.1. On the Ryzen box, 5.15.1-100
  then the 150 releases of 6.1 in the gate's order: 6.1 1,316 -> 502
  MB, all 250 releases 1,714 -> 899 MB. At the gate the rule also
  moved the monthly Wikipedia page tables, each month a family of its
  own, onto bases two months back and the September one to alone:
  0.73 GB more there, most of the kernels' 0.81 GB gain. The next
  release lifts only a family's first object that sits at the cap,
  when its family first needs it (measured on the box: the kernels
  as here, the Wikipedia tables as in v0.14.7).
- **The store keeps a version's base among its own kind.** An object
  whose base holds under 98% of its fingerprints starts a family (a
  new kernel major holds 0.85–0.94 of the old one's releases; point
  releases hold 0.99–1.00 of the last, a 16-day Ubuntu image 0.97,
  monthly Wikipedia tables 0.69–0.99), and past the depth cap a version's base is its
  family's first object, not the chain's root. At the terabyte gate
  every kernel release sat in one chain rooted at 5.15.1, and every
  fifth 6.1 and 6.6 release was a delta of 5.15.1 at 42 MB against
  2–4 MB within its series: 1.55 of the 6.6 series' 1.84 GB. Measured
  on the Ryzen 9 box, 5.15.1 then the 150 releases of 6.6 in the
  gate's order: 2,024 MB stored before, **643 MB now**, one 42 MB
  delta (6.6.1 itself against 5.15.1). The index line carries the
  family (an eighth field; older lines read as before, their family
  the chain's root). A star-shaped chain tree was tried and dropped:
  6% fewer bytes on kernels, 30% more on monthly tables, where a base
  two months back costs half again the neighbour's.
- **Whether a delta pays is judged on four 8 MB windows spread over
  the object**, each against its own base region, at the same 80% bar
  the whole must meet (the head's 32 MB at a 50% bar before). Across
  the English Wikipedia `page` dump the ratio of delta to alone runs
  56–110% by window, 68% whole; the head's verdict had stored the
  2026-09 dump alone, 1,776 MB where its delta against 2026-08 is
  1,205 MB (v0.12.0 had that delta; v0.13.0's sample lost it). An
  object holding a fingerprint several times now counts once among
  its holders. The four windows run on threads of their own: an hour
  of GitHub events put in 0.50 s on the box against 0.79 s with them
  one after another.
- The gate's read-back compares each object with the corpus file of
  its name, the index line's last field (it read the seventh, which
  the family field made the family's id, and counted every object
  failed); each gate run syncs into a directory of its own (two runs at
  once shared one, and the first to finish stopped the other's wait).

## v0.14.7 — 2026-09-24

- **The store's put is 1.6–4.0× faster, its get 1.1–1.5×.** On a
  Ryzen 9 7950X3D (16 cores), best of three, every object read back
  byte-exact: Linux 6.10.1 as a version of 6.10 (1.5 GB) put at
  1,224 MB/s against 308 before, alone at 2,545 against 668, read
  back at 1,590 against 1,051; an Ubuntu 24.04 cloud root filesystem
  (1.1 GB, gzip inside) as a version 215 against 127, read 287
  against 258; a Wikipedia table a month on (108 MB) as a version 383
  against 233. What changed: `put_file` maps the file and keeps the
  mapping as the cached copy (`put_vec` takes the bytes over; no
  second copy of the object in memory); the container path's deflate
  emulation returns at once when nothing in the object opened; an
  opened base is decoded once and cached; the base region a unit
  searches is cut to what its fingerprints reach (97% of the hits
  kept, never under the unit and 16 MB); each thread keeps one
  region-and-unit buffer; a delta under a thirty-second of the object
  is taken without also compressing the object alone; `get_to` writes
  into the caller's buffer. The Ubuntu root's version is bounded by
  the deflate emulator, which runs at zlib's own search speed per
  thread. At a terabyte, one im4gn.4xlarge next to S3
  ([report](docs/codec/benchmarks/store-gate-2026-09-24.md)): put at 372
  MB/s (243 in the 2026-09-22 run), every object read back by its own
  process at 461 MB/s (166 before; zstd -3's own read-back on that
  instance 341), the bucket restored by one process at 603 MB/s, all
  1,192 objects byte-exact both times; 46.3 GB stored against zstd
  -3's 153.5 GB, 3.32× fewer bytes (3.10× then: the hourly events
  store 9% smaller; one English Wikipedia table of fifteen went alone
  that was a delta before, 0.6 GB, to be looked at).
- **CLI reads: the decoded batch lives on huge pages.** The output
  batch is an anonymous 2 MB-aligned mapping with `MADV_HUGEPAGE`,
  the input is populated on a thread while the first units decode,
  and `-d -s` streams on one thread. One core against `zstd -d -T1`:
  Ryzen 9 7950X3D 1.00–1.30× its speed (0.65–0.81× before), Graviton3
  1.15–1.32× (1.03×), Sapphire Rapids 0.79–0.97× (0.80×). All cores:
  3.9–13.3 GB/s on the Ryzen, 3.6–10.0 GB/s on eight Graviton3 cores,
  1.9–5.1 GB/s on eight Sapphire Rapids cores.
- **CRC-32C in three lanes**: the block checksum runs three CRC
  streams over 1 KB lanes and joins them by table, so the CRC
  instruction's latency overlaps; it was a tenth of a one-core read on
  Sapphire Rapids. Bytes unchanged: the checksum's value is the same.
- **A corrupted unit fails a stream's parallel decode instead of
  hanging it**: the units after a failed one waited for their turn
  for ever; the first error now stops the rest
  (`tests/fuzz_safety.rs`).
- Library: `Store::put_vec`, `Store::put_file`, `Store::get_to`. CI
  keeps the corpus between runs and fetches enwik8 from a second host
  when the first answers with a page.

## v0.14.6 — 2026-09-24

- **Blocks are cut where the bytes' statistics change** (`src/split.rs`,
  the idea of zstd 1.5.7's pre-splitter): before each block's parse,
  sixteen bytes of every 256 in the 256 KB ahead are counted per 16 KB
  segment, and the block ends at the segment boundary where the two
  parts coded on their own statistics beat the whole by more than a few
  blocks' overhead, each part charged for describing its table; never
  under 32 KB, and the search rests after 32 windows without a cut. On
  binaries with sections of different content it pays: Silesia mozilla
  0.9% smaller (now 1.0% under zstd 1.5.5, 0.2% over zstd 1.5.7) for
  5% more write time on that file; JSON events, the NASA log, a table
  dump and enwik8 are unchanged in bytes and time. Every stream decodes
  as before (blocks were always any length up to 256 KB).

## v0.14.5 — 2026-09-24

- **`--max`'s parse is zstd -3's double-fast, no lazy step, with one
  of zstd's rules made stricter.** The lazy compare one byte on cost
  4–8% of the write time for 0.1% (a table dump) to 4% (a log) fewer
  bytes; it is gone. In its place: when only the short table matched,
  the long table's entry one byte on (loaded already) is tried and its
  match taken when it is at least two bytes longer; zstd's
  unconditional form loses 0.7% on the table dump, this one gains on
  every file. The literal Huffman lengths meet their 11-bit limit by
  package-merge (optimal) instead of halving the counts. Bytes against
  zstd -3: GitHub events −7.8%, a Wikipedia table dump −1.2%, the NASA
  log −0.6%, enwik8 −0.5%, Silesia mozilla −0.1% (zstd 1.5.5; against
  1.5.7, whose new block splitter gains 1.2% on mozilla, that file is
  +1.1%). One core on Graviton3 against `zstd -3` as installed: events
  1.05× its speed, mozilla 1.05×, enwik8 1.01×, the log and the dump
  0.89×; against `zstd -3 --single-thread` 1.03–1.26× on all five.
  Eight cores against `zstd -3 -T8`: 1.09×, 1.21×, 0.97×, 1.08×,
  0.83×. On a Ryzen 9 7950X3D (one core, zstd 1.5.7) 1.07–1.26×
  faster on all five. The CLI's one-core path writes on a second
  thread, as zstd's does; the parse loop keeps fewer values live.
  Every stream decodes as before.

## v0.14.4 — 2026-09-23

- **`--max` is now zstd -3's structure: the long-distance matcher is
  opt-in (`--long`, `-L`).** The pass that finds repeats up to 128 MB
  back was a third of the write time on logs and events; zstd -3 has
  no such pass, so `--max` now runs without it and `--max --long` is
  what `--max` was, as `zstd --long`. Library:
  `compress_into_max_long`, `compress_parallel_into_max_long`,
  `compress_records_into_max_long`; C `GLYD_LEVEL_MAX_LONG`; Python
  level `"max-long"`, Go `LevelMaxLong`. `--dense`, `--ultra`, base
  mode and the store keep the long search: their job is the ratio.
  One core on Graviton3 / Sapphire Rapids, `glyd -9` against zstd -3:
  GitHub events 0.93/0.95× the speed at 9.7% fewer bytes, the NASA
  log 0.81/0.80× at 4.1% fewer, a Wikipedia table dump 0.82/0.74× at
  1.0% fewer, Silesia mozilla 0.94/0.87× at 0.5% fewer, enwik8
  0.89/0.80× at 0.3% fewer (v0.14.3 wrote at 0.50–0.83×). Eight cores
  against `zstd -3 -T8`: events 1.08/1.14×, the log 1.07/1.07×,
  mozilla 1.05/0.99×, the dump 0.84/0.85×, enwik8 0.86× (Sapphire
  Rapids). `--max --long` against `zstd -3 --long=27`: 0.83–1.18× the
  speed at 0.3–14% fewer bytes. Every stream decodes as before.

## v0.14.3 — 2026-09-23

- **A repeat offset after zero literals is implied by the literal
  length** (flag `LL0_REP`): a match with no literal before it cannot be
  the last offset going on, so the repeat codes shift and the common
  case — records alternating between two sources — is code 0 every
  time, which is zstd's rule too. Measured with zstd's own sequences in
  both coders: ours was 3.4% behind zstd's on the table dump, now 1.1%
  (table headers). On the servers, one core, the Wikipedia table dump
  32.48 → 31.44 MB per 200 MB (zstd -3 31.18), the NASA log −0.3%,
  GitHub events −0.2%, Silesia mozilla −0.25%, at the same speed.
  Earlier files decode as before.

## v0.14.2 — 2026-09-23

- **The max level's parse takes the last offset one byte on, before
  anything the hash tables say** (zstd's double-fast order): a record
  that differs from the one before it in a byte keeps its offset, which
  codes in a couple of bits. On Graviton3 and Sapphire Rapids, one
  core: a Wikipedia table dump 6.3% smaller (34.67 → 32.48 MB for 200
  MB; zstd -3 31.18), GitHub events 0.8%, the NASA log 1.2%, Silesia
  mozilla 0.2%, at the same speed. The probe steps grow after 256
  misses instead of 64 (as zstd's double-fast).
- **Blocks are checked with CRC-32C** (flag `CRC32C`, the hardware
  instruction on aarch64 and x86-64). The Adler-like sum every earlier
  release wrote kept 16 bits of its weighted half and missed, for one,
  two bytes swapped 8 KB apart — found by the mutation fuzz once the
  parse above changed the bytes it mutates. Earlier files verify as
  before; files written from now on need v0.14.2 or later to verify.

## v0.14.1 — 2026-09-23

- **JPEG on every core.** The range coder's decision is branch-free
  (the mispredicted branch on the bit was the cost); the scan is
  written in bands on every core and, when it has restart intervals,
  parsed in bands at its markers; files of 10 MB and up take eight
  stripes. All cores against v0.13.4 (Lepton, single-threaded), every
  decode byte-exact: the 13.4 MB photo written in 0.62 s and read in
  0.29 (1.77 and 0.91); the 6.4 MB one 0.48 and 0.23 (0.97 and 0.50);
  the three of ~2 MB 0.16–0.21 and 0.07–0.10 (0.37–0.43 and
  0.19–0.22); every one smaller. One core: 12–16% slower than v0.13.4.
  v0.14.0 files read back unchanged (fixtures in `tests/data/legacy`).

## v0.14.0 — 2026-09-23

- **JPEG recoded by Glyd's own model.** `src/jpg/` (design:
  `docs/design/jpeg-recoding.md`) parses a baseline JPEG into its
  markers and coefficients and writes it back bit for bit; the
  coefficients are coded with a range coder under contexts from the
  blocks above and to the left, the first row and column predicted
  from pixel continuity across the block edge, the DC from both
  edges, in four stripes of block rows after a prefix so four cores
  share the work. Stream `GJPG` inside the `GLYDJPEG` envelope and
  inside containers (spec 2c); the kept bytes (EXIF, previews)
  compressed. `lepton_jpeg` stays only to read what v0.13.0–v0.13.4
  wrote (the `jpeg` feature). Against v0.13.4 on this Mac, every
  decode byte-exact: smaller on all five photos (13.4 MB: 9,934,880
  against 9,971,627 bytes; 6.4 MB: 4,997,778 against 5,001,278; the
  three of ~2 MB by 0.4–0.8%), 1.6–1.9× faster to write and 1.6–1.7×
  faster to read on all cores (13.4 MB: 1.02 and 0.54 s against 1.77
  and 0.91); on one core 1.3× slower each way. A progressive JPEG
  stays as it is, as before.
- The binary arithmetic coder is generic over its probability type
  (`reflate::coder::Prob`); the corrections coder is unchanged.

## v0.13.4 — 2026-09-23

- **Containers opened by Glyd's own deflate reconstruction.**
  `src/reflate/` (design: `docs/design/deflate-reconstruction.md`)
  parses a deflate stream into its blocks and tokens, runs zlib's own
  matcher over the plain text — `deflate_fast` and `deflate_slow`,
  the level's chain, lazy and nice limits, the rolling hash, the
  window, memLevel and windowBits detected from the stream — and
  builds each block's Huffman trees the way zlib does, so that for a
  stream zlib made almost nothing needs saying: what differs is coded
  with a binary arithmetic coder. Streams are cut into 1 MB chunks at
  block boundaries, each emulated from the window before it, so they
  open and close on every core. Nothing outside this repository is in
  the codec's path any more; the copy of preflate-rs stays to read
  what v0.12.0 to v0.13.3 wrote and to open the bases their deltas
  were made against. Envelope `GLYDDEF3`; segments 9–12 (spec 2b).
  Against v0.13.3 on this Mac, all cores, every decode byte-exact:
  the NASA gzip 8.19 → 8.17 MB, written in 1.2 s instead of 2.4;
  a PDF (pdfTeX, 4 KB windows) 741 → 728 KB, 0.15 s instead of 0.55,
  read in 0.06 instead of 0.15; a PNG 1.65 → 1.60 MB, 0.16 s instead
  of 0.49; a Guava jar 1.77 → 1.68 MB; a .docx 2.32 → 2.27 MB, 0.25 s
  instead of 0.70; the mixed tar.gz 10.18 → 10.11 MB, 1.8 s instead of
  3.7. On a 1 MB text through zlib at every level and strategy the
  recipe is 63–250 bytes (0.01–0.1% of the stream) where preflate's
  corrections were 28 bytes to 17 KB. Behind on one file: a PDF of
  large images whose streams are level 9 (a 4,096-deep chain per
  token) writes in 3.3 s instead of 2.1 and reads in 1.3 instead of
  0.6 — the matcher's speed on such data is the next piece of work.

## v0.13.3 — 2026-09-22

- **Containers open and close on every core.** A deflate stream of
  16 MB of content or more is cut into 8 MB chunks at block boundaries;
  each is predicted, checked and later re-created by a predictor of its
  own that first learns the 32 KB before it, so every chunk runs on its
  own core and the pieces join bit for bit (segments `DEFLATE_CHUNKED`
  and `DEFLATE_NESTED_CHUNKED`; `preflate-rs` is carried in
  `third_party/` with the chunking added, see its README). Ten cores,
  byte-exact: the 20.7 MB NASA gzip written in 2.3 s instead of 4.6,
  read in 0.26 s instead of 1.56; a 6.8 MB PDF with figures 1.9 s
  instead of 13.7, read in 0.59 s instead of 4.3; a 23 MB tar.gz 3.5 s
  instead of 6.8, read in 0.50 s instead of 1.9. One thread: the same
  as before. Corrections grow by a few hundred bytes per chunk.
- **Content reads.** `glyd -d --content`, `glyd-store --get ID
  --content`, `decompress_content` and `decompress_content_with_base`:
  the content of a gzip or zlib object stored opened — what `gunzip`
  prints, members one after the other, a tar.gz's tar — without
  re-creating the deflate stream, which is 96% of a read. The 20.7 MB
  NASA gzip on one thread: 0.36 s for the content against 1.58 s for
  the gzip back (0.11 s on ten cores; `gunzip` 0.10 s: the stored form
  is record mode, whose decode is the remaining cost). A zip, a PDF, a
  tar of gzips and an object stored closed have no content view.

## v0.13.2 — 2026-09-22

- **The default, fast and turbo levels leave containers closed.** They
  opened gzip, zip, tar, PDF, PNG and JPEG objects like every other
  level, at 0.6–5.5 MB/s on one thread, and on most then wrote the
  closed form anyway, an LZ4-class level on the content losing to the
  file's own deflate; on a jar, a JPEG and a .pptx they kept the opened
  form, whose reads run at 9–20 MB/s. Those levels exist for speed, so
  they no longer open anything: a 20.7 MB gzip goes through the default
  level at 1,529 MB/s instead of 5 (zstd -3: 1,204), a 6.8 MB PDF with
  figures in 0.00 s instead of 11.7. Containers open from `--max` up,
  as before. Files those levels wrote with an envelope still decode.

## v0.13.1 — 2026-09-22

Fixes. Every file v0.12.0 and v0.13.0 wrote reads back with this one.

- **Files that did not decode.** Since v0.12.0 a unit of a multi-unit
  stream could itself be opened as a container: a gzip member (from
  v0.13.0 also a zip, tar or PDF) that began exactly on an internal
  unit boundary got an envelope where a block was due, and the file
  failed to decode ("Implausible block header"): an error, never wrong
  bytes. Seen with v0.12.0's `--max` and v0.13.0's default level and
  `--max` on a file with a gzip member at 8 MB. A part of a stream (a
  unit, a record unit, a trial sample, an opened container's plain
  text) is never opened now, and the decoders read such files: the
  stream is read around the envelope, its inner blocks taken until they
  hold the plain text its recipe needs. Files written by the released
  binaries are in `tests/data/legacy/`, and a test reads them.
- **Containers against a base, and their speed.** v0.13.0 kept a
  container's own bytes (a tar's files and headers, a zip's directory)
  and the corrections in the recipe, out of reach of base mode: an
  Ubuntu image with 6,128 .gz files inside came out of
  `compress_with_base` at 250.7 MB in 17 s, where without opening it is
  25.6 MB. The envelope is now `GLYDDEF2`: the plain text holds the
  streams' content, then every other byte, the corrections and the
  transcoded pictures; the recipe is structure only. The same pair:
  24.8 MB in 3.6 s, decoded in 1.9 s. Tar, zip and PDF entries open on
  every core, and segments close on every core. `GLYDGZIP` (v0.12.0)
  and `GLYDDEFL` (v0.13.0) envelopes still decode, alone and against a
  base.
- When the opened object loses to the closed one, the closed
  compression already made is written instead of being made again.
- A deflate stream expands to at most 200 times its size (at least
  256 MB) before it is left closed.
- `preflate-rs` and `lepton_jpeg` are pinned to exact versions: a base
  must open to the same plain text for as long as its deltas are kept.

## v0.13.0 — 2026-09-22

### Deflate containers opened

- Zip (and so .docx, .xlsx, .pptx, .jar, .apk, .odt), zlib streams and
  PNG join gzip: `src/deflate.rs`, envelope `GLYDDEFL` (replacing
  v0.12.0's `GLYDGZIP`). Every deflate stream inside is decoded with
  what it takes to re-encode it bit for bit; headers, directories,
  stored entries and non-image chunks are kept; a PNG's image stream is
  cut back into its IDAT chunks. Entries preflate cannot reproduce stay
  as they are, and so does an object that would not shrink. The CLI's
  `--max` and `--ultra` take record mode on an opened container where
  it pays. PDF too: every stream whose data is zlib and that ends
  before an `endstream`, found by scanning. The recipe goes into the
  envelope compressed (a PDF's duplicate fonts and a jar's thousand
  entries repeat their corrections), and the object is also compressed
  closed at the same level, the smaller kept. Measured, decodes
  compared: a Guava jar 3.05 → 1.76 MB at `--max` (zstd -19 on the
  jar: 2.70), 1.14 MB cold; a GitHub source zip 2.73 → 2.28, 1.64
  cold; a 60-slide .pptx 88 → 24 KB; a 30,000-row .xlsx 1.34 → 0.47
  MB cold; a pdfTeX paper 2.22 → 0.73 MB (zstd -19: 1.04), a paper
  with figures 6.77 → 4.23 (5.54); a PNG photo 1.83 → 1.64, 1.19 cold.

### JPEG transcoded

- A JPEG is recoded losslessly by Lepton (`lepton_jpeg`, the Rust port
  of Dropbox's, behind the default feature `jpeg`): its DCT
  coefficients under an arithmetic coder with a predictor across
  blocks, envelope `GLYDJPEG`, the identical JPEG back. Six photos,
  35.9 MB: 27.3 MB, 24% fewer bytes (a JPEG XL transcode: 20%), every
  one restored byte for byte; 5–7 MB/s in, 12–14 MB/s out, one core.
  A JPEG Lepton cannot take, or that does not shrink, stays as it is.
  Inside a container too: a JPEG stored in a zip, or deflated (as an
  Office document holds its pictures), is transcoded under its entry;
  any container stored or deflated inside another is opened with a
  recipe of its own nested in the segment, four deep, and tar joins
  the containers. A 12-slide deck of photos, 6.51 MB: 5.29 MB (zstd
  -19: 6.50); a document of six PNG screenshots, 2.51 MB: 2.32 MB at
  `--max`, 1.65 MB cold (zstd -19: 2.50); a tar of six photos, 36.0
  MB: 27.3 MB, and 27.3 MB through a gzip of it; a tar.gz of a gzipped
  log, a PDF, a PNG and a .docx, 22.9 MB: 10.2 MB (zstd -19: 22.9).

### Speed, same bytes

- The store's put, where its time went (`GLYD_STORE_TIMING=1` prints
  it): the fingerprint scan now runs on every core; a 4 GB cache of
  decoded objects serves the next base and every delta on a chain (its
  root decoded once, where each object over 1 GB fetched and decoded
  its base again); a 32 MB sample decides a delta before the whole is
  tried, and its alone size is the estimate (an hour of events shares
  half its fingerprints with the hour before and gained nothing from a
  full delta). Kernels put at 800–1,600 MB/s on this Mac (300–500
  before), events at 1,300–1,900; every stored byte identical. The
  terabyte gate rerun ([report](docs/codec/benchmarks/store-gate-2026-09-22.md)):
  put 243 MB/s against 150, 1 h 21 min against 2 h 12 min, every
  object back byte-exact, the rebuild 51 min against 86.
- Dense max level (`--dense`, `compress_into_max_dense`,
  `compress_max_stream`): units stay at the far matcher's 128 MB
  instead of shrinking to give every core one; a unit's far matches
  are found by one core and its blocks parsed in 16 MB stripes by all
  of them, tables seeded with the 2 MB before each stripe, so the
  bytes are one core's at any core count: 5–9% fewer than the default
  on files of a few hundred MB, the same on files of gigabytes (the
  8.7 GB suite corpus: 3.946 against 3.939). Reads then scale only
  with the units (the suite's 8-thread decode 4.7 GB/s against 10.4),
  so it is opt-in: the CLI's `--dense`, and the store, whose objects
  are written once and read rarely. Raw results of the suite run with
  it: `benchmarks/suite/*-dense/`.

## v0.12.0 — 2026-09-22

### Gzip objects opened

- A gzip object's deflate streams are decoded to their plain text
  with what it takes to re-encode each bit for bit (`preflate-rs`,
  the crate's one dependency, behind the default feature `deflate`);
  the plain text then takes whatever was asked — a level, record
  mode, the cold level, a base — so a gzipped log costs what the log
  costs. Every encode entry point opens gzip input, every decode
  entry point closes it, and an opened object that would cost more
  than the gzip stays as it is. A gzip -6 NASA log: 20.7 MB → 8.2 MB
  at `--max -r`, 6.5 MB cold; a gzipped 512 MB kernel tree: 72.7 MB →
  56.1 MB at `--max`, 42.0 MB ultra; all back byte-exact. Through the
  store too.

### The store at a terabyte

- The gate run ([report](docs/codec/benchmarks/store-gate-2026-09-22.md)):
  1,192 objects, 1.18 TB, put into S3 from one instance, 49.0 GB
  stored against zstd -3's 153.5 GB (3.13× fewer bytes, 24× against
  raw), every object read back byte-exact, the metadata directory
  rebuilt from the bucket and verified.
- The first attempt died of memory on 20 GB objects: put now maps its
  files instead of reading them, and the last object is kept as the
  likeliest next base only up to 1 GB.
- `glyd-store --version`.

## v0.11.2 — 2026-09-21

- A lost metadata directory is rebuilt from the objects: every
  object's index lines now ride beside it in the backend as
  `<id>.index` (a pack's carry its members'), and `--rebuild` (or
  `Store::rebuild_with`) remakes the index from those sidecars and the
  fingerprint table by reading every object back. Checked live: two
  kernel tarballs put to S3, the metadata directory deleted, rebuilt
  in 15 s, verified, read back byte-exact, and a third version then
  stored as a 1.8 MB delta against the second.
- `Backend::list` on both backends.

## v0.11.1 — 2026-09-21

- Multipart upload: objects over 64 MB go to S3 as 64 MB parts on up
  to 8 connections and one completion, so objects up to 640 GB store
  and fat links fill; a failed part or completion aborts the upload,
  leaving no parts behind to be billed. Checked live: a 17 MB object
  in four parts read back whole, undersized parts refused and aborted
  cleanly, the 201 MB kernel object in three parts byte-exact. On a
  home uplink the two-kernel put took 12.2 s against 11.6 s single-put:
  the link, not the client, is the limit there.

## v0.11.0 — 2026-09-21

### The store speaks S3 itself

- `S3Backend` replaces `S3Cli`: PUT, GET, HEAD, DELETE and
  ListObjectsV2 over HTTPS with Signature V4, no AWS CLI on the
  machine. Credentials from the environment, `~/.aws/credentials`
  (`AWS_PROFILE`) or the instance/container role, refreshed before
  they expire; the region from the environment, the profile, or the
  bucket's answer; `AWS_ENDPOINT_URL` for MinIO, R2, B2, Ceph and other
  S3-compatible services. Retries with backoff on 5xx and throttling.
  Two 1.5 GB kernel tarballs put through S3, one as a 3.4 MB delta,
  read back byte-exact and verified; the two-object put took the same
  11.6 s as through the CLI on this link. Single puts up to 5 GB;
  multipart upload is next.
- `--audit s3://...` lists and reads through the same client.
- The `glyd-store` crate takes its first dependencies for this:
  `ureq` (HTTPS through rustls), `sha2`, `hmac`. The `glyd` crate
  stays at zero.

## v0.10.2 — 2026-09-21

- The codec's licenses are now exactly zstd's: BSD 3-Clause (`LICENSE`)
  or GPL version 2 (`COPYING`), at the user's option, replacing
  Apache-2.0 OR GPL-2.0. Whatever may ship zstd may ship Glyd. The store
  stays under BUSL 1.1.
- `glyd.h` and the CLI banner no longer claim GPU or AVX-512 kernels;
  there are none (AVX2 and NEON only).

## v0.10.1 — 2026-09-21

- The codec is dual-licensed, Apache-2.0 or GPL-2.0 at the user's
  option (`LICENSE`, `LICENSE-GPL2`), the choice zstd offers, so GPLv2
  projects can carry it too. The store stays under BUSL 1.1.

## v0.10.0 — 2026-09-21

### Installing
- `brew install surya-koritala/glyd/glyd` (the tap
  github.com/surya-koritala/homebrew-glyd; installs both CLIs and
  `glyd.h`); every release carries prebuilt CLIs, libraries and Python
  wheels for Linux x86_64 / aarch64 and macOS arm64
  (`.github/workflows/release.yml`), and publishes to crates.io and
  PyPI once those tokens are repository secrets.

### The codec under Apache-2.0; the store its own crate under BUSL
- The `glyd` crate (the codec, every level and mode, base mode, packs,
  shape dictionaries, the C ABI, the `glyd` CLI) is licensed under the
  Apache License 2.0. The store moved to the `glyd-store` crate
  (`glyd-store/`, a workspace member) under the Business Source License
  1.1, with its own CLI (`glyd-store DIR --put ...`, `--audit`) and its
  C ABI in `libglyd_store`, which carries the codec's ABI too. The
  bindings load `libglyd_store` when present and `libglyd` otherwise
  (everything but `Store`). `Mapping` moved to `glyd::mmap`.

## v0.9.3 — 2026-09-21

### Adoption: bindings, the audit, the spec, lzbench, packaging
- C ABI, allocating form (`include/glyd.h`): `glyd_compress2` (every
  level, record mode, thread count), `glyd_decompress2` (any stream),
  `glyd_decompressed_len`, base mode, packs (`glyd_pack`,
  `glyd_unpack_object`, `glyd_pack_len`), the store (`glyd_store_*`:
  open with a directory or an S3 url, put, get, id_of, delete,
  compact, flush, rebase, verify, stats, set_level, count), `glyd_free`;
  `glyd_compress_fast` / `_turbo` in the buffer form; `glyd_version`
  reports the crate's version. Every decoder now reads a pack (its
  objects back to back).
- Python (`bindings/python`, ctypes, `pip install`) and Go
  (`bindings/go`, cgo) bindings over that ABI, each with a test that
  round-trips every level, record mode, base mode, packs and the store.
- `glyd --audit DIR|s3://bucket/prefix [--sample N]`: a sample of the
  objects (runs of consecutive names at eight places in the listing)
  through a store, against zstd -3 per object when the CLI is there,
  scaled to the listing with the yearly cost at S3 Standard's list
  price.
- `docs/spec.md`: the formats as a map for decoder writers (block
  framings and flags, every envelope's layout, the store's files).
- `contrib/lzbench`: Glyd in lzbench (`setup.sh <checkout>` builds it
  in; levels 1 default, 2 fast, 3 turbo, 4 max, 5 ultra); run and
  checked on an lzbench checkout.
- Packaging: crates.io metadata (the crate excludes the corpus, the
  benchmarks and the bindings), a Homebrew formula (`Formula/glyd.rb`).

## v0.9.2 — 2026-09-21

### Write speed, and the corpus rerun on AWS
- The suite (`scripts/bench_aws_suite.sh`, both machines, every decode
  checked; [docs/benchmarks/suite-2026-09-21.md](docs/codec/benchmarks/suite-2026-09-21.md)):
  `--max` 3.939 over the 8.7 GB corpus (zstd -3 3.851) at 1,512 MB/s
  on 8 Graviton3 cores against zstd -3's 1,969 — 0.77× (0.61× in the
  previous report), decoding at 10,413 against 1,422; one core 233
  against 313 (0.74×), decode 1,571 against 1,425. Sapphire Rapids:
  1,122 against 1,513 at 8 threads, 266 against 377 on one. `--max -r`
  4.712 at 643 MB/s; `--ultra` 4.663 (zstd -19 4.664); `--ultra -r`
  5.224. In the S3 workflow `--max`'s reads now cost less CPU than
  zstd -3's on Graviton3 (9.7 against 10.7 s over the corpus), so it
  is the cheapest row at every read rate: a terabyte-year at 1 / 10 /
  100 reads a month $71.6 / $81.3 / $178 against zstd -3's $73.3 /
  $84.1 / $191; `--max -r` $61.7 / $82.4 / $289.
- The max level's finder tables are zstd -3's size (17/16 bits, 768
  KB) instead of 2 MB: on Graviton3 and Sapphire Rapids the 2 MB
  tables ran 10–25% slower for 0.5–1.5% fewer bytes (on an M1 the
  difference is 2–7%). One core, `benchmarks/max`: JSON events
  330/463 MB/s against zstd -3's 440/633 (Graviton3 / Sapphire Rapids),
  a table dump 301/420 against 331/462, a root filesystem 178/248
  against 115/294. Where the time goes: the parse 45–80%, the
  long-distance pass 7–45% (JSON), the entropy coder 10–18%.
- The CLI maps its input file instead of reading it first, and at
  `--max` and `--ultra` writes each unit as it finishes from a writer
  thread (`compress_stream`), so the output never sits whole in memory
  and the write overlaps the compressing: a 512 MB file at `--max` on
  ten cores 1,060 → 1,500 MB/s (a root filesystem) and 2,090 → 2,940
  (JSON events); in-process the level runs at 1,760 and 4,200.
- Measured and not taken: probing only the first repeat offset (no
  faster, 2–3% more bytes); 16/15 tables (5–12% faster again, 1–2%
  more bytes).

## v0.9.1 — 2026-09-21

### The store: S3, rebase, a second candidate
- `Backend` trait for the objects' bytes: `LocalBackend` (a directory)
  and `S3Cli` (an S3 bucket through the AWS CLI, `aws s3 cp` per
  object; the library carries no HTTP client); `Store::open_with`.
  CLI `--s3 s3://bucket/prefix`. Metadata (index, table) stays local.
  Round trip through a real bucket verified.
- `rebase(id)` / `--rebase ID`: an object stored alone again, one
  decode to read; a later index line for an id replaces the earlier.
- Two base candidates when the second scores at least half the first:
  both tried on the first 32 MB, the smaller delta wins the object. On
  the bucket: 1,313.6 -> 1,312.1 MB (the single candidate was already
  within a few percent of ideal), put 63 -> 70 s.
- The per-object fingerprint files are gone (the table on disk is the
  record).

## v0.9.0 — 2026-09-21

### The store, complete
- `delete(id)` (a tombstone in the index; the bytes stay while a live
  object's chain runs through them), `compact()` (removes what no live
  object needs: deleted objects off every live chain, packs whose
  members are all deleted; returns the bytes freed), `verify()` (every
  live object read back and checked), `id_of(name)`, `set_level`
  (`Max`, `Ultra`, `Cold` for objects stored alone and packs; deltas at
  the ultra level under `Ultra`). Deleted objects are never chosen as
  bases. CLI: `--find NAME`, `--delete ID`, `--compact`, `--verify`;
  `--ultra` / `--cold` with `--store` set the level.
- Put keeps the last large object in memory as the likeliest next base,
  and judges a delta against the object alone estimated from its first
  64 MB when that settles it either way (a version's delta is a few
  percent of the estimate, an unrelated object's about all of it),
  compressing the whole object alone only in between. The bucket put
  79 -> 63 s (620 MB/s end to end), same bytes; a version of the last
  object put runs at 900 MB/s. An estimate used alone, without the
  exact check in between, chose bases that were not worth it (the
  bucket 1,314 -> 1,890 MB) — measured, and not shipped.

## v0.8.1 — 2026-09-21

### The store at scale
- The fingerprint table lives on disk: an open-addressing hash table
  (12-byte slots, the fingerprint and the object id, linear probing, a
  fingerprint's last eight holders kept) mapped into memory through
  libc's `mmap`, at most half full, doubled in a fresh file when it
  fills. The store's memory no longer grows with what it holds: the
  39 GB bucket's table is 100 MB on disk and the put's memory is the
  object's own working set. Same bytes (1,314 MB, 29.9x), 480 MB/s end
  to end.
- Small objects (under 256 KB) go into packs of about 2 MB, one stored
  object each (`flush` writes the open pack; `Drop` flushes); `get`
  decodes the pack and slices, keeping the last pack decoded. 2,000
  GitHub events put one by one: 9.0x against zstd -3's 3.6x per event.
- Objects stored alone go through record mode where it pays
  (`compress_records_into_max`), so a log or a dump put into a store
  gets its columns.

## v0.8.0 — 2026-09-21

### The store: compression across objects
- `Store::open(dir)`, `put(name, data)`, `get(id)`, `entries`, `stats`;
  CLI `--store DIR --put FILE...`, `--get ID -o`, `--stats`. Each
  object's fingerprints (one sparse anchor in 4 KB) are looked up in
  the store's table (the last eight holders of each); the stored object
  sharing the most is its base, taken when the delta (`--base`) saves a
  fifth or more of the object alone; chains at most four long, the
  chain's root past that. A 39 GB bucket (six Ubuntu image builds, the
  fifteen Linux 6.10 releases, two months of three Wikipedia tables,
  twelve hours of GitHub events; `scripts/download_bucket.sh`): 1,334
  MB against zstd -3's 6,132 MB per object, 4.6x, put at 500 MB/s end
  to end and read back at 270 MB/s with the file written, every object
  byte-exact; by family 13.9x, 5.2x, 2.0x, 1.3x. The
  research pass that led here: experiments/research/README.md, H.

### Packs: small objects as one stream
- `compress_pack(objects, out, level)`, `decompress_pack`,
  `decompress_pack_object(pack, i)`, `pack_len`; CLI `--pack files...`,
  `--unpack dir`. Envelope `GLYDPACK`: the count, the lengths as
  zigzag deltas compressed at the max level, then the concatenation in
  record mode where it pays. 1 MB packs of 1 KB objects at `--max`:
  JSON events 42.4x (zstd -3 + dict per object 10.6x), NASA log 15.2x
  (5.3x), HDFS 16.2x (6.0x), CSV telemetry 8.9x (3.8x), taxi CSV 7.6x
  (3.9x); 40-130 MB/s to pack, an object read back in 0.5-1.7 ms.
  Record mode's pay decision now samples an eighth of a small input
  (at least 256 KB) instead of the whole of it.

### Shape dictionaries: record mode for small objects
- `ShapeDict::train(sample)`, `compress`, `decompress`, `to_bytes`,
  `from_bytes`; CLI `--shape-train`, `--shape`. The dictionary carries
  the shape (delimited, JSON lines, or a log's skeletons: punctuation
  between runs of letters and digits), the frames lines take with a
  column per hole, the columns' types (integers with a recency ring
  and deltas, times, decimals, dictionaries seeded with the sample's
  values by frequency, constants, text) and an LZ `Dict` trained on
  such objects' images. An object is a compact image: a byte per row,
  then every column's values, each column self-delimiting; unknown
  lines stay raw. 1–4 KB objects cut from real files: JSON lines 14.6×
  and 24.3× (zstd -3 + dict 10.6× and 13.0×), CSV telemetry 5.8× and
  7.9× (3.8×, 4.4×), HDFS log 6.7× and 9.7× (6.0×, 7.4×), NASA log
  5.1× and 7.3× (5.3×, 6.4×). 60–150 MB/s to code, 55–430 MB/s to
  decode, one core. The same objects packed into one record-mode
  stream cost 2–4× less than zstd + dict per object.

## v0.7.0 — 2026-09-20

### The cold level: context mixing
- `glyd --cold` (`compress_into_cold`, `compress_parallel_into_cold`,
  `compress_records_into_cold` with `-r`): every bit predicted from
  eleven contexts (byte orders 1-4, 6, 8; the word and the one before;
  the column and the byte above; the JSON key; the longest earlier
  match) through paq-style bit histories, mixed by two networks, two
  SSE stages, a binary arithmetic coder; 32 MB units coded from an
  empty model, in parallel, each with a checksum in the envelope
  (`GLYDCOLD`); every decoder reads it. 64 MB slices, two threads: JSON
  events 22.5x (zstd -19 14.6x, `--ultra` 15.9x, zpaq -m5 22.8x), NASA
  log `-r` 31.1x (15.7x, 26.4x, 31.7x), page_props dump `-r` 11.6x
  (6.2x, 8.6x, 11.1x), webster 7.1x (4.8x, 4.8x, 7.3x); the HDFS and
  Spark logs (128 MB, `-r`) 33.7x and 65.2x against zstd -19's 16.0x
  and 25.2x; 1.2-1.5 MB/s per core each way, 400 MB per thread. Record mode decides whether
  its transform pays at the max level whatever the level.

## v0.6.0 — 2026-09-20

### Base mode: content found wherever it moved, ultra at full speed
- Each unit's region of the base is chosen from a coarse map of the
  base (its sparse anchors, one per KB, found with the matcher's vector
  scan at 3-4 GB/s and sorted by the hash of the 32 bytes at each): the
  96 MB window holding the most of the unit's own anchors, or the base
  around the unit's position when its content is new. A version with
  48 MB inserted before the kernel tree costs 18.4 MB against 33.5 MB
  with the fixed window (zstd -3 --patch-from: 18.7 MB). The consecutive
  pairs are unchanged within 0.5%; `--max --base` runs at 720-1,700
  MB/s on ten M1 cores (was 860-2,020: the map's cost).
- `--ultra --base` inserted each unit's whole 96 MB region into the
  tree finder, which reaches 8 MB back: it now starts at the window's
  edge and runs at the plain `--ultra` speed, 3-11 MB/s on ten M1 cores
  against 1-4 before (the kernel pair 483 s, the new version alone at
  `--ultra` 555 s), the bytes the same.
- Chains measured (`scripts/download_chain.sh`, `scripts/bench_chain.sh`):
  the 15 Linux 6.10 point releases cost 228 MB each against the one
  before (zstd -3 --patch-from 260 MB; stored one by one 3.0-3.2 GB) or
  246 MB each against 6.10 (zstd 265 MB), a step 1.8 MB and the delta
  against a base 14 releases old 3.6 MB.

### Record mode: templates
- Logs whose lines vary in shape (application and system logs) take a
  fourth shape: each line's template (its text with a hole where every
  token holding a digit was) goes into a dictionary, and the tokens
  become typed columns keyed by template and slot; lines past the
  column budget stay raw. loghub 2.0, 128 MB of each, 10 cores: HDFS
  `--max -r` 22.0 against zstd -3's 10.5 and zstd -19's 16.0 (`--ultra
  -r` 27.5), Spark 47.0 against 14.5 and 25.2 (53.6), BGL 15.9 against
  11.0 and 22.4 (28.9), Android 17.9 against 12.9 and 23.0 (25.4);
  writes at 260-460 MB/s, reads at 1,200-1,400 MB/s. The levers were
  sized first (experiments/research/README.md): version chains, these
  log shapes, context mixing for cold data, float columns.

### Reads
- The record-mode rebuild decodes a column at a time into tables and
  assembles the rows by copy (reserved space, no length branch per
  value; integers through a digit-pair table; the minute's prefix of a
  time column kept and copied as a block; a ring for the recency list;
  16-byte padded dict8 entries; varints of up to three bytes from one
  load). One core, M1 Max: int columns 489 -> 810 MB/s, dictionaries
  344 -> 1,076, times 477 -> 1,815; the NASA log 509 -> 734, JSON
  lines 734 -> 1,117, the taxi CSV 260 -> 409. Record images are
  unchanged.
- The S3 workflow rerun on both AWS machines: the CLI's decompress
  CPU per 8.7 GB fell from 14.5 to 11.7 s on Graviton3 for `--max`
  (zstd -3: 10.9) and from 19.2 to 14.2 on Sapphire Rapids (zstd -3:
  10.4); `--ultra` 11.1 against zstd -19's 12.5. A terabyte-year at
  ten reads a month: `--max` $83.1, `--max -r` $83.6, zstd -3 $84.2.
- The reference codecs (zstd, LZ4, Snappy, LZAV) are dev-dependencies:
  the benchmarks link them, the library and CLI carry none.

## v0.5.0 — 2026-09-20

### Base mode
- `glyd --base old new` / `compress_with_base`: a new version of an
  object compressed against the old one, decodable with it (`glyd -d
  --base old`, `decompress_with_base`). Units of 32 MB are parsed with
  the base around their own position as history (32 MB of slack each
  way), the long-distance matcher reaching all of it; the decoder reads
  the base in place. Against zstd 1.5.7 `--patch-from` on the same
  machine, byte-exact: Wikipedia page-table dumps a month apart
  `--max` 1.79 MB at 863 MB/s (zstd -3 patch 3.84 MB at 409, zstd -19
  patch 1.30 MB at 2), `--ultra` 1.23 MB; Ubuntu cloud root filesystems
  16 days apart 5.31 MB at 2,018 MB/s (zstd -3 8.82 MB at 654, zstd -19
  5.61 MB at 39), `--ultra` 4.59 MB; Linux 6.10 -> 6.10.1 3.04 MB at
  1,980 MB/s (zstd -3 3.26 MB at 560, zstd -19 2.58 MB at 30), `--ultra`
  2.04 MB. Plain `--max` on those
  files: 33, 287 and 200 MB. Design notes in docs/design/format-v7.md;
  the measurement that led here in experiments/structure/README.md.
- A far match's cap of 130 bytes per sequence applied to the
  repeat-offset continuation as well; a repeat carries no offset bits,
  so the rest of the match is now one sequence. Plain `--max` gains 1%
  on JSON events.
- The long-distance matcher's table grows with the input (a slot per
  16 bytes, up to 2^25 entries).
- The CLI decodes a batch of units at a time into one reused buffer
  and writes as it goes (`decompress_stream`): the memory is a batch,
  not the file, and no output page is touched for the first time after
  the first batch; the library's parallel paths run on scoped worker
  threads (`set_threads`) instead of rayon.

## v0.4.0 — 2026-09-20

### Long-distance matching
- The max and ultra levels find repeats of 32 bytes or more up to 128 MB
  back (`src/ldm.rs`): one pass over the input before the parse, with
  content-defined anchors (one position in 16, found 16 at a time with
  NEON or AVX2) hashing the 32 bytes after them into a 16 MB table whose
  entries carry a hash check; matches are verified, extended both ways
  and handed to the parse, which takes one wherever it beats the local
  finder. Format v9 offsets grow to 27 bits (30 offset codes; v8 blocks
  keep 26, and a table with fewer symbols than its version allows still
  decodes). A far match is capped at 130 bytes per sequence so the
  decoder's one-load walk holds its extra bits, the rest following as a
  repeat-offset sequence. Parallel units grow to one per core, up to
  128 MB (the matcher's reach is the unit).
- The pass runs at 1.2-2 GB/s on one core. The max level gates it:
  after 4 MB and 16 MB (or half the input) it stops on data whose
  repeats are too few or too near to pay (media, Parquet, most SQL
  dumps), which keep 92-96% of their speed; the ultra level runs it
  whole. Where it stays on, the max level compresses at 63-85% of its
  former speed for 3-16% fewer bytes. One core, M1 Max, 128 MB of
  GitHub Archive JSON: `--max` 11.63 -> 9.73 MB at 577 MB/s (zstd -3
  12.90 MB at 895; `zstd -3 --long=27` 10.20 MB at 433), `--ultra`
  7.78 MB (zstd -19 8.96, `zstd -19 --long=27` 7.80); NASA access
  log 13.22 -> 11.92 MB at 435 MB/s (`zstd -3 --long=27` 13.63 MB at
  383); Silesia `--max` 3.259 -> 3.302 at 247 MB/s (290 before; zstd
  -3 3.205 at 335). The 8.7 GB corpus on 10 cores: `--max` 3.89 ->
  3.96 at 2,000 MB/s (2,400 before; zstd -3 3.85 at 4,000), JSON
  events 11.49 -> 13.26 (zstd -3 10.46); `--ultra` 4.65 (zstd -19
  4.66), JSON events 16.40 (zstd -19 15.07).

### Record mode
- `glyd -r` / `compress_records_with`: delimited lines, SQL dumps and
  JSON lines become typed column streams (integer, decimal and
  date-time deltas, dictionaries with recency ranks, text) before the
  level, in parallel 32 MB units, rebuilt byte for byte; other data is
  left as it is; input the transform does not pay on (API events with
  hashes and free text, binaries) takes the plain parallel path. JSON
  lines: a column per key path, typed values leave holes in a frame of
  the structure, keys and text. Telemetry as rows, 128 MB slices, 10
  cores: a cluster trace as CSV `--max -r` 12.6 against zstd -3's 4.5
  and zstd -19's 6.9, as JSON lines 54.6 against 15.7 and 28.7; daily
  weather 19.6 / 47.0 against 7.0 / 18.7 and 12.0 / 31.6; taxi trips
  exported to CSV 8.9 against 5.6 and 8.4 (`scripts/download_ext_corpus.sh`). Whole 8.7 GB corpus, 10 cores: `--ultra -r`
  5.20 against zstd -19's 4.66 (SQL dumps 1.43x smaller, access logs
  1.54x, JSON 1.09x through the plain level's matcher); `--max -r`
  4.75 at 1,100 MB/s. Design notes in
  docs/design/format-v7.md; the prototypes and measurements that led
  here in experiments/structure/.

### Small objects and dictionaries
- `Dict`: a prepared dictionary (trained content plus entropy tables)
  for small objects; `Dict::train` (cover selection as zstd's fastcover,
  scoring each distinct string once), `to_bytes`/`from_bytes`,
  `compress_with_dict`, `compress_with_dict_ultra`,
  `decompress_with_dict`. The object is parsed in place against the
  dictionary's own seeded tables; the decoder copies from the content
  and borrows the dictionary's built tables.
- Format v9: compact framing for blocks of at most 32 KB (one marker
  byte, varint lengths, a 5-10 byte sub-header, single-stream sections
  under 1,024 symbols, no padding on disk): 207 -> 21 bytes of framing
  on a 4 KB object. Every earlier format decodes unchanged
  (tests/format_compat.rs holds v0.2.0, v0.3.0 and v0.4.0 output).
- The ultra level with a dictionary prices its parse from the
  dictionary's tables.
- Per-object work cut: entropy tables and codes built once per
  dictionary, table costs from a lookup, buffers kept across calls,
  single-stream decode paths (three code chains at once, one-load
  batches).

GitHub Archive JSON objects, Apple M1 Max, one core, 110 KB
dictionaries trained on other objects (zstd's numbers without a
checksum; Glyd writes 4 bytes per object): 1 KB objects `--max` + Dict
ratio 4.75 (zstd -3 + dict 4.96), compress 245 MB/s (454), decode 920
MB/s (1,117); 4 KB 6.28 (6.42), 321 (588), 1,209 (1,440); 16 KB 7.65
(7.66), 394 (635), 1,674 (1,890). `--ultra` + Dict: 5.25 / 7.13 / 8.84
(zstd -19 + dict 5.47 / 7.41 / 8.95). Before this work the same objects
compressed to 2.15 / 3.87 / - with a window-only dictionary at 6 MB/s
and decoded at 170 MB/s.

### Verification and benchmarks
- `scripts/verify_roundtrip.sh` (every level and core mode through the
  CLI, byte-compared; corrupted copies rejected or decoded exactly),
  `scripts/download_bench_corpus.sh` (~9 GB of logs, JSON, SQL dumps
  and Parquet with a separate training set), `examples/bench_suite.rs`
  (Glyd against zstd -3, zstd -19 and LZ4 at a stated thread count,
  every decode checked, peak memory, small-object latencies),
  `scripts/s3_workflow.sh` (compress, upload, download, decompress,
  verify, monthly cost), `scripts/bench_aws_suite.sh` (all of it on
  Graviton3 and Sapphire Rapids), `scripts/report_suite.py`.
- The format-compatibility fixtures are now committed (they were
  ignored by the `*.glyd` rule; CI failed on every push since they were
  added).
- Results of the program on Graviton3 and Sapphire Rapids:
  docs/benchmarks/suite-2026-09.md (raw rows in benchmarks/suite/).

### Parallel paths
- The parallel compressors cut the input into units of at least 2 MB
  (v6 levels), 8 MB (`--max`) and 16 MB (`--ultra`) instead of 256 KB,
  growing with the input (two units per core, up to 64 MB): JSON events
  lost 4.7% to 8 MB units against the sequential ratio, 1% at 64 MB. Each unit is
  still a chain of its own (parallel decode, random access), and the
  ratio now stays within 0.5-0.7% of the sequential path; at 256 KB the
  CLI's multi-core default was giving up 3% (default level), 6.6%
  (`--max`) and 13% (`--ultra`). Multi-core decode of files with few
  units is correspondingly less parallel (Silesia on 10 cores: 31,900
  MB/s against 42,900).

### Ultra level
- Blocks are split where the parse's statistics change
  (`v7_ultra::split_points`); prices carry the parse's own prior at
  weight 2 and half a bit per literal. Silesia 3.925 → 3.946 (zstd -19:
  4.006), decode 2,150 → 2,090 MB/s.
- x86-64: the walk's and the tANS batch's per-stream state through
  memory: +6% max-level decode on Sapphire Rapids.

## v0.3.0 — 2026-09-19

### Format v8
Every level of the entropy-coded family now writes format v8; v7 (and
v6) files from earlier releases decode unchanged (tests/format_compat.rs
holds v0.2.0 output as fixtures).
- 8 MB window (26 offset codes).
- Section layout: 24-bit sub-stream sizes and one padding per section
  instead of per stream; tANS counts as width + mantissa; literal tables
  as nibbles with unused-symbol runs. Per-block overhead 950 → 421
  bytes.
- Length codes with direct codes to 15 (runs) and 34 (matches) and
  short buckets before the log2 ones.

Silesia, M1 Max, same run: `--ultra` 3.80 → **3.93** (zstd -16 3.83,
zstd -19 4.01), decode 2,150 MB/s (1.3× zstd -19); `--max` 3.22 →
**3.25** (zstd -3 3.20), decode 1,890 MB/s (1.27× zstd -3). Design
notes: docs/design/format-v7.md, "Format v8".

### Library
- The ultra finder sizes its tables to the input per call: 2 MB for a
  256 KB chunk, 64 MB for an input that fills the window.
- `bits::Stream` (a sub-stream with its own length and the bytes to the
  section's end) replaces bare slices in the decoders' signatures.

## v0.2.0 — 2026-09-19

### Levels
- **`--ultra` / `-19`** (format v7, same decoder): optimal parse on a
  binary-tree match finder, every position priced in the coder's own
  bits ([design](docs/codec/design/ultra-parse.md)). Silesia ratio 3.80 vs
  `--max`'s 3.22; zstd -16 3.83, zstd -19 4.01 (3.91 inside Glyd's 2 MB
  window). Compresses at 4.8 MB/s; its output decodes at 2,190 MB/s,
  1.3× zstd -19's. `compress_into_ultra`, `compress_parallel_into_ultra`,
  `compress_with_dict_ultra`; C `glyd_compress_ultra`,
  `glyd_compress_ultra_parallel`.

### Platforms
- x86-64 `--max` decoder: an AVX2+BMI2 entry point and loop shapes for
  16 registers (stream-major entropy batches, the NEON copy structure,
  split walk tables). Sapphire Rapids decode 858 → 1,300 MB/s in the
  published run (zstd -3: 1,260 MB/s); default builds gain the same.
- Cross-platform benchmarks re-run; `ultra_bench` added to the script.

### CLI
- `-19` / `--ultra`; `--single-core` is now `-s` (`-1` was `--fast`).

### Fixed
- Nothing user-visible; see CHANGELOG-BENCH.md for the measurement trail.

## v0.1.0 — 2026-09-19

First public release.

### Levels
- **default** (format v6): LZAV-class parse, minimum match 7. Silesia
  ratio 2.19, decode 6,900 MB/s (1.6× liblz4), compress 340 MB/s.
- **`--fast` / `-1`**: LZ4-class finder, minimum match 5. Ratio 2.18,
  decode 4,900 MB/s, compress 550 MB/s.
- **`--turbo` / `-t`**: minimum match 10. Ratio 1.88, decode 9,200 MB/s
  (2.1× liblz4).
- **`--max` / `-9`** (format v7): 8-way interleaved Huffman literals,
  tANS-coded sequences with repeat offsets, 2 MB window, double-fast
  lazy parse; three-pass decoder. Ratio 3.22 vs zstd -3's 3.20, decode
  1,860 MB/s (1.3× zstd -3), compress 300 MB/s.

### Platforms
- aarch64 NEON decoders for v6 and v7; x86-64 AVX2 decoder for v6 and a
  portable scalar path everywhere else.
- Multi-core compression and decompression over independent 256 KB blocks.

### APIs
- Rust: `compress_into{,_fast,_turbo,_max}`, `compress_parallel_into*`,
  `decompress`, `decompress_into`, `decompress_parallel*`,
  `compress_with_dict` / `decompress_with_dict` (v7), `GlydReader` /
  `GlydWriter` (v6 streaming).
- C ABI (`include/glyd.h`, `libglyd`): `glyd_compress*`,
  `glyd_decompress*`, `glyd_max_compressed_len`, `glyd_version`.
- CLI `glyd`: compress/decompress, level flags, pipes, `-b` benchmark.

### Safety
- Every decoder fuzzed with 1,000,000 random mutations per run into
  exact-size buffers with sentinel guards; no per-call allocation in the
  decoder (1.5 MB thread-local scratch for v7).

### Known gaps
- `--max` compresses at ~90% of zstd -3's speed and decodes 1.3× (not 2×).
- `--max` beats zstd -3 on 3 of 5 extended-corpus files (loses 0.6% on
  repetitive JSON).
- No AVX2 v7 decoder yet (scalar on x86); streaming adapters are v6-only.
