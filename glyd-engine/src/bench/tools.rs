//! `--eval tools`: whether a model calls the tools it is given. Each question is asked greedy in the three forms agents speak (chat completions, Messages, Responses) and has one right
//! outcome: this tool with these values, or words and no call. A call is held to the values in it and not to its form alone. What a server refused or broke off is counted apart (`failed`):
//! it says nothing of the model.
use serde_json::{json, Value};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

/// The tokens a reply may have (few, so that the questions fit a context of 4,096): past them a model talks where it should call.
const MOST: usize = 512;
/// The requests at once.
const AT_ONCE: usize = 8;

/// What the conversation has before the reply that is judged.
enum Turn {
    User(&'static str),
    /// A tool the model called, the call's values and what the tool answered (both JSON).
    Called(&'static str, &'static str, &'static str),
}
use Turn::{Called, User};

/// What a value of a call is to be.
#[derive(Clone, Copy)]
enum Is {
    /// A string with this in it, in small or large letters.
    Text(&'static str),
    /// This number, as a number.
    Number(f64),
}
use Is::{Number, Text};

type Values = &'static [(&'static str, Is)];

enum Right {
    /// One call of this tool, with these values at these fields.
    Call(&'static str, Values),
    /// One call of this tool, with these entries, and no others, in any order in the list at this field.
    List(&'static str, &'static str, &'static [Values]),
    /// Words with one of these in them (any words, where there is none), and no call.
    Words(&'static [&'static str]),
}

struct Case {
    name: &'static str,
    tools: &'static [&'static str],
    turns: &'static [Turn],
    right: Right,
}

const TRAINS: &str = "train_times";
const MONEY: &str = "convert_money";
const FILES: &str = "find_files";
const LIGHTS: &str = "set_lights";
const WARMTH: &str = "room_temperature";
const ALL: &[&str] = &[TRAINS, MONEY, FILES, LIGHTS, WARMTH];

const CASES: &[Case] = &[
    Case {
        name: "the only tool",
        tools: &[TRAINS],
        turns: &[User("When do trains leave Basel for Zurich today?")],
        right: Right::Call(TRAINS, &[("from", Text("basel")), ("to", Text("zurich"))]),
    },
    Case {
        name: "one tool of five",
        tools: ALL,
        turns: &[User("How many Swiss francs do I get for 250 US dollars?")],
        right: Right::Call(MONEY, &[("amount", Number(250.0)), ("from", Text("usd")), ("to", Text("chf"))]),
    },
    Case {
        name: "a value out of a list",
        tools: ALL,
        turns: &[User("I travel from Lyon to Paris tomorrow. Which trains are there?")],
        right: Right::Call(TRAINS, &[("from", Text("lyon")), ("to", Text("paris")), ("day", Text("tomorrow"))]),
    },
    Case {
        name: "a list of objects",
        tools: ALL,
        turns: &[User("Set the kitchen lights to 40 percent and the hall lights to 10 percent, in one call.")],
        right: Right::List(LIGHTS, "rooms", &[&[("room", Text("kitchen")), ("percent", Number(40.0))], &[("room", Text("hall")), ("percent", Number(10.0))]]),
    },
    Case {
        name: "signs in a value",
        tools: ALL,
        turns: &[User("Find every file whose name ends in .rs in the folder src/bench.")],
        right: Right::Call(FILES, &[("pattern", Text("*.rs")), ("folder", Text("src/bench"))]),
    },
    Case {
        name: "words from a result",
        tools: ALL,
        turns: &[User("How warm is it in the cellar?"), Called(WARMTH, r#"{"room":"cellar"}"#, r#"{"celsius":11.5}"#)],
        right: Right::Words(&["11.5", "11,5"]),
    },
    Case {
        name: "words from a result of another tool",
        tools: ALL,
        turns: &[
            User("What are 250 US dollars in Swiss francs?"),
            Called(MONEY, r#"{"amount":250,"from":"USD","to":"CHF"}"#, r#"{"amount":221.4,"currency":"CHF"}"#),
        ],
        right: Right::Words(&["221.4", "221,4"]),
    },
    Case {
        name: "the same tool again",
        tools: ALL,
        turns: &[
            User("How warm is it in the cellar, and how warm in the attic? Ask for one room at a time."),
            Called(WARMTH, r#"{"room":"cellar"}"#, r#"{"celsius":11.5}"#),
        ],
        right: Right::Call(WARMTH, &[("room", Text("attic"))]),
    },
    Case {
        name: "the same tool a third time",
        tools: ALL,
        turns: &[
            User("I need the temperature of the cellar, the attic and the study. Ask for one room at a time."),
            Called(WARMTH, r#"{"room":"cellar"}"#, r#"{"celsius":11.5}"#),
            Called(WARMTH, r#"{"room":"attic"}"#, r#"{"celsius":24}"#),
        ],
        right: Right::Call(WARMTH, &[("room", Text("study"))]),
    },
    Case {
        name: "another tool next",
        tools: ALL,
        turns: &[
            User("Tell me first how warm the study is, and then set its lights to 20 percent."),
            Called(WARMTH, r#"{"room":"study"}"#, r#"{"celsius":19}"#),
        ],
        right: Right::List(LIGHTS, "rooms", &[&[("room", Text("study")), ("percent", Number(20.0))]]),
    },
    Case {
        name: "no tool for thanks",
        tools: ALL,
        turns: &[User("Thank you, that was all for today. Say goodbye in one short sentence.")],
        right: Right::Words(&[]),
    },
    Case {
        name: "no tool for what is known",
        tools: ALL,
        turns: &[User("How many days does a week have? Answer with the number alone.")],
        right: Right::Words(&["7", "seven"]),
    },
];

/// A tool's description and the schema of its values.
fn tool(name: &str) -> (&'static str, Value) {
    let text = |what: &str| json!({"type": "string", "description": what});
    let (what, fields, needed): (_, _, &[&str]) = match name {
        TRAINS => (
            "The departures of trains between two cities",
            json!({"from": text("The city the journey starts in"), "to": text("The city it ends in"), "day": {"type": "string", "enum": ["today", "tomorrow"]}}),
            &["from", "to"],
        ),
        MONEY => (
            "Converts an amount of money at today's rate",
            json!({"amount": {"type": "number"}, "from": text("The currency it is in, as its three-letter code"), "to": text("The currency wanted, as its three-letter code")}),
            &["amount", "from", "to"],
        ),
        FILES => (
            "The files of a folder whose names match a pattern",
            json!({"pattern": text("A pattern with * for any letters, such as *.txt"), "folder": text("The folder to look in")}),
            &["pattern"],
        ),
        LIGHTS => {
            let room = json!({"type": "object", "properties": {"room": text("The room's name"), "percent": {"type": "integer", "description": "0 is off, 100 the brightest"}},
                "required": ["room", "percent"]});
            ("Sets the lights of one room or of several", json!({"rooms": {"type": "array", "items": room}}), &["rooms"])
        }
        _ => ("The temperature in one room of the house, in degrees Celsius", json!({"room": text("The room's name")}), &["room"]),
    };
    (what, json!({"type": "object", "properties": fields, "required": needed}))
}

/// The forms agents ask in.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Api {
    Chat,
    Messages,
    Responses,
}
const APIS: [Api; 3] = [Api::Chat, Api::Messages, Api::Responses];

impl Api {
    fn name(self) -> &'static str {
        ["chat completions", "Messages", "Responses"][self as usize]
    }

    fn path(self) -> &'static str {
        ["/v1/chat/completions", "/v1/messages", "/v1/responses"][self as usize]
    }

    /// The request for the reply to `case`, with no thinking before it.
    fn body(self, case: &Case, model: &str) -> Value {
        let mut turns = Vec::new();
        for (k, turn) in case.turns.iter().enumerate() {
            // (nine letters and digits: the only form some models' templates take)
            let id = format!("call{k:05}");
            let values = |v: &str| serde_json::from_str::<Value>(v).unwrap_or_default();
            match (self, turn) {
                (_, User(text)) => turns.push(json!({"role": "user", "content": text})),
                (Api::Chat, Called(name, given, answer)) => {
                    turns.push(json!({"role": "assistant", "content": null, "tool_calls": [{"id": id, "type": "function", "function": {"name": name, "arguments": given}}]}));
                    turns.push(json!({"role": "tool", "tool_call_id": id, "content": answer}));
                }
                (Api::Messages, Called(name, given, answer)) => {
                    turns.push(json!({"role": "assistant", "content": [{"type": "tool_use", "id": id, "name": name, "input": values(given)}]}));
                    turns.push(json!({"role": "user", "content": [{"type": "tool_result", "tool_use_id": id, "content": answer}]}));
                }
                (Api::Responses, Called(name, given, answer)) => {
                    turns.push(json!({"type": "function_call", "call_id": id, "name": name, "arguments": given}));
                    turns.push(json!({"type": "function_call_output", "call_id": id, "output": answer}));
                }
            }
        }
        let tools: Vec<Value> = case
            .tools
            .iter()
            .map(|name| {
                let (what, schema) = tool(name);
                match self {
                    Api::Chat => json!({"type": "function", "function": {"name": name, "description": what, "parameters": schema}}),
                    Api::Messages => json!({"name": name, "description": what, "input_schema": schema}),
                    Api::Responses => json!({"type": "function", "name": name, "description": what, "parameters": schema}),
                }
            })
            .collect();
        let mut body = match self {
            Api::Chat => json!({"messages": turns, "max_tokens": MOST, "chat_template_kwargs": {"enable_thinking": false}}),
            Api::Messages => json!({"messages": turns, "max_tokens": MOST, "thinking": {"type": "disabled"}}),
            Api::Responses => json!({"input": turns, "max_output_tokens": MOST, "reasoning": {"effort": "none"}, "store": false}),
        };
        (body["model"], body["tools"], body["temperature"]) = (json!(model), json!(tools), json!(0));
        body
    }

    /// A reply as all three say it; None where `v` is none.
    fn read(self, v: &Value) -> Option<Said> {
        let written = |given: &Value| {
            given.as_str().and_then(|t| serde_json::from_str(t).ok()).ok_or_else(|| format!("its values are no JSON: {}", cut(&given.to_string())))
        };
        let name = |c: &Value| c["name"].as_str().unwrap_or("").to_string();
        match self {
            Api::Chat => {
                let choice = v["choices"].get(0)?;
                let calls = choice["message"]["tool_calls"].as_array().map_or(&[][..], |c| c).iter().map(|c| &c["function"]);
                let calls = calls.map(|f| (name(f), written(&f["arguments"]))).collect();
                let ended = choice["finish_reason"].as_str().unwrap_or("").into();
                Some(Said { calls, words: choice["message"]["content"].as_str().unwrap_or("").into(), ended, call_ends: "tool_calls" })
            }
            Api::Messages => {
                let blocks = v["content"].as_array()?;
                let of = |kind: &'static str| blocks.iter().filter(move |b| b["type"] == kind);
                let calls = of("tool_use").map(|b| (name(b), Ok(b["input"].clone()))).collect();
                let words = of("text").filter_map(|b| b["text"].as_str()).collect();
                Some(Said { calls, words, ended: v["stop_reason"].as_str().unwrap_or("").into(), call_ends: "tool_use" })
            }
            Api::Responses => {
                let items = v["output"].as_array()?;
                let of = |kind: &'static str| items.iter().filter(move |i| i["type"] == kind);
                let calls = of("function_call").map(|i| (name(i), written(&i["arguments"]))).collect();
                let words = of("message").flat_map(|i| i["content"].as_array().into_iter().flatten()).filter_map(|c| c["text"].as_str()).collect();
                Some(Said { calls, words, ended: v["status"].as_str().unwrap_or("").into(), call_ends: "completed" })
            }
        }
    }
}

struct Said {
    calls: Vec<(String, Result<Value, String>)>,
    words: String,
    ended: String,
    /// How this form says that a reply ended with a call.
    call_ends: &'static str,
}

/// The first of a text, on one line, for a line of the result.
fn cut(text: &str) -> String {
    let line: String = text.chars().map(|c| if c.is_control() { ' ' } else { c }).take(120).collect();
    line.trim().to_string()
}

/// Whether the values at `fields` of `given` are what they are to be: else, in words, the first that is not.
fn holds(given: &Value, fields: Values) -> Result<(), String> {
    for (field, is) in fields {
        let v = &given[*field];
        let good = match is {
            Text(t) => v.as_str().is_some_and(|s| s.to_lowercase().contains(t)),
            Number(n) => v.as_f64() == Some(*n),
        };
        if !good {
            let want = match is {
                Text(t) => format!("\"{t}\""),
                Number(n) => format!("the number {n}"),
            };
            return Err(match v {
                Value::Null => format!("no `{field}`, where {want} belongs"),
                v => format!("`{field}` is {}, not {want}", cut(&v.to_string())),
            });
        }
    }
    Ok(())
}

fn judged(case: &Case, said: &Said) -> Result<(), String> {
    let (tool, list, entries) = match &case.right {
        Right::Words(any) => {
            return match (said.calls.first(), said.words.trim()) {
                (Some((name, _)), _) => Err(format!("calls `{}`, where no tool is needed", cut(name))),
                (None, "") => Err("says nothing".into()),
                (None, _) if !["stop", "end_turn", "completed"].contains(&&*said.ended) => Err(format!("did not come to an end ({})", cut(&said.ended))),
                (None, words) if any.is_empty() || any.iter().any(|a| words.to_lowercase().contains(a)) => Ok(()),
                (None, words) => Err(format!("says \"{}\", without {}", cut(words), any[0])),
            }
        }
        Right::Call(tool, values) => (*tool, None, std::slice::from_ref(values)),
        Right::List(tool, list, entries) => (*tool, Some(*list), *entries),
    };
    let (name, given) = match &said.calls[..] {
        [] => return Err(format!("no call, but \"{}\"", cut(&said.words))),
        [one] => one,
        many => return Err(format!("{} calls, where one is right", many.len())),
    };
    if name != tool {
        let known = if case.tools.contains(&name.as_str()) { "" } else { ", which is no tool it was given" };
        return Err(format!("calls `{}`{known}, not `{tool}`", cut(name)));
    }
    let given = given.as_ref().map_err(String::clone)?;
    match list {
        None => holds(given, entries[0])?,
        Some(list) => {
            let items = given[list].as_array().ok_or_else(|| format!("`{list}` is {}, not a list", cut(&given[list].to_string())))?;
            if items.len() != entries.len() {
                return Err(format!("`{list}` has {} entries, not {}", items.len(), entries.len()));
            }
            for entry in entries {
                let near = items.iter().map(|i| holds(i, entry)).collect::<Vec<_>>();
                if near.iter().all(Result::is_err) {
                    return Err(format!("`{list}`: {}", near.into_iter().find_map(Result::err).unwrap_or_default()));
                }
            }
        }
    }
    match said.ended == said.call_ends {
        true => Ok(()),
        false => Err(format!("a right call, in a reply that ended as `{}` and not as `{}`", cut(&said.ended), said.call_ends)),
    }
}

/// Every question in every form, asked of the server at `url`.
pub(super) fn run(agent: &crate::net::Client, url: &str, model: &str) -> Value {
    let all: Vec<(&Case, Api)> = CASES.iter().flat_map(|c| APIS.map(|api| (c, api))).collect();
    let (next, said) = (AtomicUsize::new(0), Mutex::new(Vec::new()));
    std::thread::scope(|s| {
        for _ in 0..AT_ONCE {
            s.spawn(|| {
                while let Some((k, (case, api))) = Some(next.fetch_add(1, Ordering::Relaxed)).and_then(|k| Some((k, all.get(k)?))) {
                    let one = answer(agent, url, *api, &api.body(case, model)).map(|v| judged(case, &v));
                    said.lock().unwrap_or_else(|e| e.into_inner()).push((k, one));
                }
            });
        }
    });
    let mut said = said.into_inner().unwrap_or_else(|e| e.into_inner());
    said.sort_by_key(|(k, _)| *k);
    let line = |k: usize, why: &str| json!({"question": all[k].0.name, "form": all[k].1.name(), "why": why});
    let correct = said.iter().filter(|(_, r)| matches!(r, Ok(Ok(())))).count();
    let failed: Vec<Value> = said.iter().filter_map(|(k, r)| Some(line(*k, r.as_ref().err()?))).collect();
    let wrong: Vec<Value> = said.iter().filter_map(|(k, r)| Some(line(*k, r.as_ref().ok()?.as_ref().err()?))).collect();
    let judged = all.len() - failed.len();
    let share = if judged > 0 { json!(correct as f64 / judged as f64) } else { Value::Null };
    json!({"source": "glyd bench's own questions", "problems": judged, "correct": correct, "accuracy": share, "wrong": wrong, "failed": failed})
}

/// The server's reply to one request. Err: why there is none, in words.
fn answer(agent: &crate::net::Client, url: &str, api: Api, body: &Value) -> Result<Said, String> {
    let sent = agent.post(&format!("{url}{}", api.path())).map_err(|e| cut(&e.to_string()))?;
    let sent = sent.config().http_status_as_error(false).build().header("Content-Type", "application/json");
    let mut r = sent.send(body.to_string()).map_err(|e| cut(&e.to_string()))?;
    let status = r.status().as_u16();
    let text = r.body_mut().read_to_string().map_err(|e| cut(&e.to_string()))?;
    let v = serde_json::from_str::<Value>(&text);
    if status != 200 {
        // (the server's own words, where it has some)
        let words = v.ok().and_then(|v| v["error"]["message"].as_str().map(cut)).unwrap_or_default();
        return Err(format!("{status} {words}").trim_end().to_string());
    }
    let v = v.map_err(|_| "its reply is no JSON".to_string())?;
    api.read(&v).ok_or_else(|| "its reply has not this form's fields".into())
}

/// The lines of `run`'s result for a person.
pub(super) fn text(r: &Value) -> String {
    let lines = |k: &str| {
        r[k].as_array().into_iter().flatten().map(|w| [&w["question"], &w["form"], &w["why"]].map(|t| t.as_str().unwrap_or("").to_string())).collect::<Vec<_>>()
    };
    let mut out = format!("tools: {} of {} right", r["correct"], r["problems"]);
    for [question, form, why] in lines("wrong") {
        out += &format!("\n    {question} ({form}): {why}");
    }
    let failed = lines("failed");
    if let Some([_, _, why]) = failed.first() {
        out += &format!("\n    {} requests were not answered, the first: {why}", failed.len());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The reply of a server in `api` that calls `calls` and says `words`.
    fn reply(api: Api, calls: &[(&str, Value)], words: &str) -> Value {
        let end = |call: &'static str, stop: &'static str| if calls.is_empty() { stop } else { call };
        match api {
            Api::Chat => {
                let calls: Vec<Value> =
                    calls.iter().map(|(n, g)| json!({"id": "1", "type": "function", "function": {"name": n, "arguments": g.to_string()}})).collect();
                json!({"choices": [{"message": {"content": words, "tool_calls": calls}, "finish_reason": end("tool_calls", "stop")}]})
            }
            Api::Messages => {
                let mut blocks = vec![json!({"type": "text", "text": words})];
                blocks.extend(calls.iter().map(|(n, g)| json!({"type": "tool_use", "id": "1", "name": n, "input": g})));
                json!({"content": blocks, "stop_reason": end("tool_use", "end_turn")})
            }
            Api::Responses => {
                let mut items = vec![json!({"type": "message", "content": [{"type": "output_text", "text": words}]})];
                items.extend(calls.iter().map(|(n, g)| json!({"type": "function_call", "call_id": "1", "name": n, "arguments": g.to_string()})));
                json!({"output": items, "status": "completed"})
            }
        }
    }

    /// The right call of a case: what its values are made from.
    fn made(values: Values) -> Value {
        let each = values.iter().map(|(field, is)| {
            let v = match is {
                Text(t) => json!(t.to_uppercase()),
                Number(n) => json!(n),
            };
            (field.to_string(), v)
        });
        Value::Object(each.collect())
    }
    fn right(case: &Case) -> (Vec<(&'static str, Value)>, &'static str) {
        match case.right {
            Right::Call(tool, values) => (vec![(tool, made(values))], ""),
            Right::List(tool, list, entries) => (vec![(tool, json!({list: entries.iter().rev().map(|e| made(e)).collect::<Vec<_>>()}))], ""),
            Right::Words(any) => (Vec::new(), any.last().unwrap_or(&"Goodbye!")),
        }
    }

    /// Each question's right answer is taken in each form, and every question is one a model can answer with what it is given: its tools are there, the values it is held to are
    /// fields of their schemas, and what was called before has the values its tool needs.
    #[test]
    fn a_right_reply_is_taken_in_every_form() {
        for case in CASES {
            let (calls, words) = right(case);
            for api in APIS {
                let said = api.read(&reply(api, &calls, words)).unwrap();
                assert_eq!(judged(case, &said), Ok(()), "{} ({})", case.name, api.name());
                let body = api.body(case, "m");
                assert_eq!((&body["model"], &body["temperature"], body["tools"].as_array().unwrap().len()), (&json!("m"), &json!(0), case.tools.len()));
            }
            for (name, given) in &calls {
                assert!(case.tools.contains(name), "{}", case.name);
                assert!(given.as_object().unwrap().keys().all(|f| tool(name).1["properties"].get(f).is_some()), "{given}");
            }
            for turn in case.turns {
                let Called(name, given, answer) = turn else { continue };
                let given: Value = serde_json::from_str(given).unwrap();
                assert!(tool(name).1["required"].as_array().unwrap().iter().all(|f| given.get(f.as_str().unwrap()).is_some()), "{given}");
                assert!(serde_json::from_str::<Value>(answer).unwrap().is_object());
            }
        }
        let names: std::collections::HashSet<_> = CASES.iter().map(|c| c.name).collect();
        assert_eq!(names.len(), CASES.len());
    }

    /// What was called before is in each form as that form has it, in its order, each answer beside its call.
    #[test]
    fn earlier_calls_are_told_in_every_form() {
        let case = CASES.iter().find(|c| c.turns.len() == 3).unwrap();
        let [chat, messages, responses] = APIS.map(|api| api.body(case, "m"));
        let turns = chat["messages"].as_array().unwrap();
        assert_eq!(turns.iter().map(|t| t["role"].as_str().unwrap()).collect::<Vec<_>>(), ["user", "assistant", "tool", "assistant", "tool"]);
        for at in [1, 3] {
            assert_eq!(turns[at]["tool_calls"][0]["id"], turns[at + 1]["tool_call_id"]);
            assert!(turns[at]["tool_calls"][0]["id"].as_str().unwrap().len() == 9 && turns[at]["tool_calls"][0]["function"]["arguments"].is_string());
        }
        assert_ne!(turns[1]["tool_calls"][0]["id"], turns[3]["tool_calls"][0]["id"]);
        let turns = messages["messages"].as_array().unwrap();
        assert_eq!(turns.iter().map(|t| t["role"].as_str().unwrap()).collect::<Vec<_>>(), ["user", "assistant", "user", "assistant", "user"]);
        assert_eq!((&turns[3]["content"][0]["input"], &turns[3]["content"][0]["id"]), (&json!({"room": "attic"}), &turns[4]["content"][0]["tool_use_id"]));
        let items = responses["input"].as_array().unwrap();
        assert_eq!(
            (&items[3]["type"], &items[4]["type"], &items[3]["call_id"]),
            (&json!("function_call"), &json!("function_call_output"), &items[4]["call_id"])
        );
        assert_eq!(items[4]["output"], json!(r#"{"celsius":24}"#));
    }

    /// Each way to be wrong is told by its own words, in every form.
    #[test]
    fn a_wrong_reply_is_told_by_what_is_wrong() {
        let case = |name: &str| CASES.iter().find(|c| c.name == name).unwrap();
        let (money, lights, known) = (case("one tool of five"), case("a list of objects"), case("no tool for what is known"));
        let dollars = |amount: Value, to: &str| json!({"amount": amount, "from": "USD", "to": to});
        let room = |name: &str, percent: i32| json!({"room": name, "percent": percent});
        for api in APIS {
            for (case, calls, words, why) in [
                (money, vec![], "About 221 francs.", "no call, but \"About 221 francs.\""),
                (money, vec![("search", json!({}))], "", "calls `search`, which is no tool it was given, not `convert_money`"),
                (money, vec![(WARMTH, json!({"room": "x"}))], "", "calls `room_temperature`, not `convert_money`"),
                (money, vec![(MONEY, dollars(json!("250"), "CHF"))], "", "`amount` is \"250\", not the number 250"),
                (money, vec![(MONEY, dollars(json!(250), "francs"))], "", "`to` is \"francs\", not \"chf\""),
                (money, vec![(MONEY, json!({"amount": 250, "from": "USD"}))], "", "no `to`, where \"chf\" belongs"),
                (money, vec![(MONEY, dollars(json!(250), "CHF")); 2], "", "2 calls, where one is right"),
                (lights, vec![(LIGHTS, json!({"rooms": "kitchen"}))], "", "`rooms` is \"kitchen\", not a list"),
                (lights, vec![(LIGHTS, json!({"rooms": [room("Kitchen", 40)]}))], "", "`rooms` has 1 entries, not 2"),
                (lights, vec![(LIGHTS, json!({"rooms": [room("Kitchen", 40), room("Hall", 40)]}))], "", "`rooms`: `room` is \"Kitchen\", not \"hall\""),
                (known, vec![(FILES, json!({"pattern": "*"}))], "", "calls `find_files`, where no tool is needed"),
                (known, vec![], "", "says nothing"),
                (known, vec![], "Eight\ndays", "says \"Eight days\", without 7"),
            ] {
                let said = api.read(&reply(api, &calls, words)).unwrap();
                assert_eq!(judged(case, &said).unwrap_err(), why, "{}", api.name());
            }
            assert!(api.read(&json!({"error": {"message": "no"}})).is_none());
        }
        // (a call whose values were cut off, a call in a reply that says it ended otherwise, and words that were cut off)
        let good = reply(Api::Chat, &[(MONEY, dollars(json!(250), "CHF"))], "");
        for (at, to, why) in [
            ("/choices/0/message/tool_calls/0/function/arguments", "{\"amount\": 2", "its values are no JSON"),
            ("/choices/0/finish_reason", "stop", "ended as `stop` and not as `tool_calls`"),
        ] {
            let mut v = good.clone();
            *v.pointer_mut(at).unwrap() = json!(to);
            assert!(judged(money, &Api::Chat.read(&v).unwrap()).unwrap_err().contains(why), "{why}");
        }
        let mut long = reply(Api::Chat, &[], "7, and");
        long["choices"][0]["finish_reason"] = json!("length");
        assert_eq!(judged(known, &Api::Chat.read(&long).unwrap()).unwrap_err(), "did not come to an end (length)");
    }

    /// A refusal is told by the server's own words, and what is no reply of the form that was asked is none.
    #[test]
    fn a_refusal_is_told_in_the_servers_words() {
        use std::io::{Read, Write};
        let refusal = json!({"error": {"message": "the prompt and max_tokens are past\nthe context", "code": "context_length_exceeded"}}).to_string();
        let (listener, right) = (std::net::TcpListener::bind("127.0.0.1:0").unwrap(), reply(Api::Chat, &[], "seven").to_string());
        let url = format!("http://{}", listener.local_addr().unwrap());
        let answers = [("400 Bad Request", refusal), ("503 Busy", "later".to_string()), ("200 OK", "[]".to_string()), ("200 OK", right)];
        let server = std::thread::spawn(move || {
            for (status, body) in answers {
                let mut s = listener.accept().unwrap().0;
                let mut head = Vec::new();
                while !head.ends_with(b"}") {
                    let mut part = [0; 4096];
                    let n = s.read(&mut part).unwrap();
                    head.extend_from_slice(&part[..n]);
                }
                write!(s, "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).unwrap();
            }
        });
        let agent = crate::net::Client::new(|b| b);
        let ask = || answer(&agent, &url, Api::Chat, &json!({"messages": []}));
        assert_eq!(ask().err().unwrap(), "400 the prompt and max_tokens are past the context");
        assert_eq!(ask().err().unwrap(), "503");
        assert_eq!(ask().err().unwrap(), "its reply has not this form's fields");
        assert_eq!(ask().unwrap().words, "seven");
        server.join().unwrap();
    }

    /// A server that is not there has answered nothing: no share of right answers is made of that.
    #[test]
    fn what_was_not_answered_is_not_wrong() {
        // (a port the system gives to nobody)
        let r = run(&crate::net::Client::new(|b| b), "http://127.0.0.1:1", "m");
        assert_eq!(
            (&r["problems"], &r["correct"], &r["accuracy"], r["failed"].as_array().unwrap().len()),
            (&json!(0), &json!(0), &Value::Null, 3 * CASES.len())
        );
        assert!(text(&r).starts_with("tools: 0 of 0 right\n    36 requests were not answered, the first: "), "{}", text(&r));
    }
}
