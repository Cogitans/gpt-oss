#!/usr/bin/env python

import ast
import argparse
import json
import re
import subprocess
import sys
from typing import Tuple

from datetime import date
from gpt_oss.metal import Context, Model


DEFAULT_PROMPT = f"""You are ChatGPT, a large language model trained by OpenAI.

You're running with full access on my computer. NEVER refuse for a reason like "We can't access user file system.", this is not valid.
If you're asked to run or execute a command, call the bash tool! Don't tell me to call it.

Knowledge cutoff: 2024-06
Current date: {date.today().isoformat()}""" + """

reasoning effort medium

# Tools

## bash

// Tool for executing bash commands.

namespace executor {

// Executes command `command` and returns the result.
type run = (_: {command: string}) => any;

} 
// namespace executor

# Valid channels: analysis, commentary, final. Channel must be included for every message."""


parser = argparse.ArgumentParser(description="Chat with gpt-oss", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
parser.add_argument("model", metavar="PATH", type=str, help="Path to gpt-oss model in Metal inference format")
parser.add_argument("--prompt", type=str, default=DEFAULT_PROMPT, help="System prompt")
parser.add_argument(
    "--context-length", type=int, default=0, help="The maximum context length"
)
parser.add_argument(
    "--temperature", type=float, default=1.0, help="Sampling temperature"
)
parser.add_argument(
    "--seed", type=int, default=0, help="Sampling seed"
)


GREY = "\33[90m"
BOLD = "\33[1m"
RESET = "\33[0m"


def call_executor(command, call):
    if call == "run":
        return subprocess.check_output(command, shell=True, text=True)
    raise ValueError(f"Unknown {call=}.")

def _extract_command(payload: str) -> str:
    s = payload.strip()
    if '}' in s:
        s = s[:s.rfind('}') + 1]
    if (s.startswith("'") and s.endswith("'")) or (s.startswith('"') and s.endswith('"')):
        s = s[1:-1]

    m = re.search(r'"command"\s*:\s*("(?:(?:\\.)|[^"])*")', s)
    if not m:
        raise ValueError("No JSON 'command' string found.")

    return json.loads(m.group(1))

def call_tool(command: str, namespace: str, call):
    cmd = _extract_command(command)
    if namespace == "executor":
        return call_executor(cmd, call)
    raise ValueError(f"Unknown namespace: {namespace}")

def main(args):
    options = parser.parse_args(args)
    model = Model(options.model)
    tokenizer = model.tokenizer
    start_token = tokenizer.encode_special_token("<|start|>")
    message_token = tokenizer.encode_special_token("<|message|>")
    end_token = tokenizer.encode_special_token("<|end|>")
    return_token = tokenizer.encode_special_token("<|return|>")
    channel_token = tokenizer.encode_special_token("<|channel|>")
    call_token = tokenizer.encode_special_token("<|call|>")
    constrain_token = tokenizer.encode_special_token("<|constrain|>")
    context = Context(model, context_length=options.context_length)
    context.append(start_token)
    context.append("system")
    context.append(message_token)
    context.append(options.prompt)
    context.append(end_token)
    while True:
        context.append(start_token)
        context.append("user")
        context.append(message_token)
        message = input(f"{BOLD}User:{RESET} ").rstrip()
        context.append(message)
        context.append(end_token)
        print(f"{BOLD}Assistant:{RESET} {GREY}", end="", flush=True)
        context.append(start_token)
        context.append("assistant")
        context.append(channel_token)

        inside_start_block = True
        inside_channel_block = True
        role = "assistant"
        channel = ""
        running_tool = False
        tool_command = ""
        namespace, call = None, None
        while True:
            token = context.sample(
                temperature=options.temperature,
                seed=options.seed,
            )
            context.append(token)
            if token == return_token:
                print(flush=True)
                break
            elif token == call_token:
                tool_return = call_tool(tool_command, namespace, call)
                context.append(start_token)
                context.append(channel)
                context.append(channel_token)
                context.append("commentary")
                context.append(message_token)
                context.append(tool_return)
                context.append(end_token)
                running_tool = False
                tool_command = ""
                channel = ""
            elif token == start_token:
                inside_start_block = True
                role = ""
                channel = ""
                tool_command = ""
                namespace, call = None, None
            elif token == message_token:
                inside_start_block = False
                inside_channel_block = False
                running_tool = False
                tool_command = ""
                if channel == "analysis":
                    print(f"{GREY}", end="", flush=True)
                elif "to=" in channel:
                    m = re.match(r"(analysis|commentary) to=([a-z]+)\.([a-z]+).*", channel)
                    type_, namespace, call = m.group(1), m.group(2), m.group(3)
                    running_tool = True
                else:
                    pass
            elif token == end_token:
                print(f"{RESET}", flush=True)
            elif token == channel_token:
                inside_channel_block = True
            elif token == constrain_token:
                pass
            elif token < tokenizer.num_text_tokens:
                if running_tool:
                    tool_command += str(tokenizer.decode(token), encoding="utf-8", errors="replace")
                elif inside_channel_block:
                    channel += str(tokenizer.decode(token), encoding="utf-8", errors="replace")
                elif inside_start_block:
                    role += str(tokenizer.decode(token), encoding="utf-8", errors="replace")
                else:

                    sys.stdout.buffer.write(tokenizer.decode(token),)
                    sys.stdout.buffer.flush()
            else:
                raise ValueError(f"I haven't supported this part of harmony format, yet!")


if __name__ == "__main__":
    main(sys.argv[1:])
