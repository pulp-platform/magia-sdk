// Copyright (C) 2018-2026 ETH Zurich and University of Bologna
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// SPDX-License-Identifier: Apache-2.0
//
// Replaces parse_s19.pl + s19tomem.py: parses an SREC (S19) object dump
// directly and splits it into instruction/data $readmemh stimuli, with no
// intermediate text format.
//
// Usage: s19tomem <input.s19> <instr_out.txt> <data_out.txt>
//                 <instr_base> <instr_size> <data_base>
//
// The layout arguments (hex with 0x, or decimal) are the instrram ORIGIN/LENGTH
// and the dataram ORIGIN of the target's link.ld; the Makefile reads them from
// there, so nothing here can go stale when the linker script changes.
//
// The instruction file is a dense image of [instr_base, instr_base+instr_size).
// The data file is a dense, zero-filled image of DATA_DENSE_SIZE bytes from
// data_base. Every other byte (e.g. a .data larger than DATA_DENSE_SIZE, or
// .l2ext) is appended to the data file as sparse "@<address>" runs: both files
// are $readmemh'd into the same (sparse) L2 model, so any address works.

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::io::{self, Write, BufWriter};
use std::process;

// Size of the zero-filled data image. Not a layout fact: dataram is far larger
// (15 MB), and dumping it whole would cost a text line per byte. Anything the
// program puts beyond this window still loads, as sparse runs.
const DATA_DENSE_SIZE: u32 = 0x70000;

// Parses a layout argument: hex with a 0x/0X prefix, else decimal.
fn parse_u32(s: &str) -> Option<u32> {
    match s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        Some(h) => u32::from_str_radix(h, 16).ok(),
        None => s.parse().ok(),
    }
}

// Value of one ASCII hex digit, or None if `b` isn't 0-9/A-F/a-f.
fn hex_nibble(b: u8) -> Option<u32> {
    match b {
        b'0'..=b'9' => Some((b - b'0') as u32),
        b'A'..=b'F' => Some((b - b'A' + 10) as u32),
        b'a'..=b'f' => Some((b - b'a' + 10) as u32),
        _ => None,
    }
}

// Parses a 2-hex-char string into the byte it represents (e.g. "3F" -> 0x3F).
fn hex_byte(s: &[u8]) -> Option<u8> {
    Some(((hex_nibble(s[0])? << 4) | hex_nibble(s[1])?) as u8)
}

// Parses a hex string of any length into a u32, most-significant digit first.
fn hex_u32(s: &[u8]) -> Option<u32> {
    let mut v = 0u32;
    for chunk in s {
        v = (v << 4) | hex_nibble(*chunk)?;
    }
    Some(v)
}

// Parses one S3 SREC line:
//
//   S3 CC AAAAAAAA DD DD ... KK
//      |  |        |       checksum (1 byte, ignored, same as before)
//      |  |        payload data bytes (0 or more)
//      |  32-bit address, big-endian, 8 hex chars
//      byte count of everything after this field (4 addr + N data + 1 checksum)
//
// Calls store(address, byte) for every data byte on the line. Anything that
// isn't a well-formed S3 record (other record types S0/S1/S2/S5/S7/S8/S9,
// or a malformed line) is silently skipped.
fn parse_s3_line(line: &[u8], mut store: impl FnMut(u32, u8)) {
    if line.len() < 4 || &line[0..2] != b"S3" {
        return;
    }
    let count = match hex_byte(&line[2..4]) {
        Some(c) => c as usize,
        None => return,
    };
    if count < 5 || line.len() < 4 + count * 2 {
        return;
    }
    let data_len = count - 5;
    let addr = match hex_u32(&line[4..12]) {
        Some(a) => a,
        None => return,
    };
    for i in 0..data_len {
        let off = 12 + i * 2;
        let byte = match hex_byte(&line[off..off + 2]) {
            Some(b) => b,
            None => continue,
        };
        store(addr.wrapping_add(i as u32), byte);
    }
}

// Writes one $readmemh stimulus file: a "@<hex address>" header line
// followed by one two-hex-digit byte per line, then the `extra` bytes as
// further "@<hex address>" runs of consecutive addresses.
// `trailing_newline` selects whether there is a trailing newline
// after the last byte.
fn write_mem_file(
    path: &str,
    base: u32,
    mem: &[u8],
    extra: &BTreeMap<u32, u8>,
    trailing_newline: bool,
) -> io::Result<()> {
    let f = fs::File::create(path)?;
    let mut w = BufWriter::new(f);
    writeln!(w, "@{:08x}", base)?;
    let total = mem.len() + extra.len();
    let mut i = 0;
    let mut next_addr: Option<u32> = None;
    let bytes = mem.iter().map(|b| (None, *b)).chain(extra.iter().map(|(a, b)| (Some(*a), *b)));
    for (addr, b) in bytes {
        if let Some(a) = addr {
            if next_addr != Some(a) {
                writeln!(w, "@{:08x}", a)?;
            }
            next_addr = Some(a.wrapping_add(1));
        }
        i += 1;
        if !trailing_newline && i == total {
            write!(w, "{:02x}", b)?;
        } else {
            writeln!(w, "{:02x}", b)?;
        }
    }
    w.flush()
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() != 7 {
        eprintln!(
            "usage: {} <input.s19> <instr_out.txt> <data_out.txt> <instr_base> <instr_size> <data_base>",
            args[0]
        );
        process::exit(1);
    }
    let in_path = &args[1];
    let instr_path = &args[2];
    let data_path = &args[3];
    let layout: Vec<u32> = args[4..7]
        .iter()
        .map(|a| {
            parse_u32(a).unwrap_or_else(|| {
                eprintln!("error: bad layout argument '{}'", a);
                process::exit(1);
            })
        })
        .collect();
    let (instr_base, instr_size, data_base) = (layout[0], layout[1], layout[2]);
    let ends = (instr_base.checked_add(instr_size), data_base.checked_add(DATA_DENSE_SIZE));
    let (instr_end, data_end) = match ends {
        (Some(ie), Some(de)) if ie <= data_base || de <= instr_base => (ie, de),
        _ => {
            eprintln!(
                "error: instr [{:#x}, +{:#x}) and data [{:#x}, +{:#x}) overlap or wrap",
                instr_base, instr_size, data_base, DATA_DENSE_SIZE
            );
            process::exit(1);
        }
    };

    let bytes = match fs::read(in_path) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("error: could not read '{}': {}", in_path, e);
            process::exit(1);
        }
    };

    // Simulated instruction/data memories, zero-filled, to be dumped below.
    let mut instr_mem = vec![0u8; instr_size as usize];
    let mut data_mem = vec![0u8; DATA_DENSE_SIZE as usize];
    // Everything else, written to the data file after data_mem.
    let mut extra_mem = BTreeMap::new();

    for line in bytes.split(|&b| b == b'\n') {
        let line = trim(line);
        if line.is_empty() {
            continue;
        }
        // Route each decoded byte to whichever memory its address falls
        // into (or to extra_mem if it's outside both ranges).
        parse_s3_line(line, |addr, byte| {
            if addr >= data_base && addr < data_end {
                data_mem[(addr - data_base) as usize] = byte;
            } else if addr >= instr_base && addr < instr_end {
                instr_mem[(addr - instr_base) as usize] = byte;
            } else {
                extra_mem.insert(addr, byte);
            }
        });
    }

    if let Err(e) = write_mem_file(instr_path, instr_base, &instr_mem, &BTreeMap::new(), true) {
        eprintln!("error: could not write '{}': {}", instr_path, e);
        process::exit(1);
    }
    if let Err(e) = write_mem_file(data_path, data_base, &data_mem, &extra_mem, false) {
        eprintln!("error: could not write '{}': {}", data_path, e);
        process::exit(1);
    }
}

// Trims leading/trailing whitespace (spaces, '\r' from CRLF endings, etc.)
// from a line without copying it.
fn trim(line: &[u8]) -> &[u8] {
    let mut start = 0;
    let mut end = line.len();
    while start < end && (line[start] as char).is_whitespace() {
        start += 1;
    }
    while end > start && (line[end - 1] as char).is_whitespace() {
        end -= 1;
    }
    &line[start..end]
}
