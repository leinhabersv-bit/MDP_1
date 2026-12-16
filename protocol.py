"""Strict newline protocol shared by host, mock transport and Arduino."""
import re
DESTINATIONS = ('WET','PLASTIC','PAPER','METAL','REJECT')
TOKEN = re.compile(r'^[A-Za-z0-9_-]{1,32}$')

def parse(line):
    fields = line.strip().split(',')
    lengths = {'BOOT':1,'READY':2,'ITEM':4,'ACK':3,'DONE':4,'ERR':4,'CLEAR':2}
    if not fields or len(fields) != lengths.get(fields[0], -1):
        raise ValueError('Invalid message shape')
    if any(not TOKEN.fullmatch(x) for x in fields):
        raise ValueError('Invalid protocol token')
    if fields[0] == 'ITEM' and (not fields[3].isdigit() or not 0 <= int(fields[3]) <= 1023):
        raise ValueError('Invalid probe reading')
    if fields[0] == 'DONE' and fields[3] not in DESTINATIONS:
        raise ValueError('Invalid destination')
    return fields
