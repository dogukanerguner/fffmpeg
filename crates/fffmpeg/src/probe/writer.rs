//! The section tree of ffprobe and its output writers (`default`, `compact`, `csv`, `flat`,
//! `ini`, `json`, `xml`), driven the way ffprobe drives them: section header, fields, footer.
use fffmpeg_core::Rational;
use std::io::Write;

/// Every section ffprobe knows, in the order of its own table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sec {
    Root,
    Chapters,
    Chapter,
    ChapterTags,
    Error,
    Format,
    FormatTags,
    Frames,
    Frame,
    FrameTags,
    FrameSideDataList,
    FrameSideData,
    LibraryVersions,
    LibraryVersion,
    Packets,
    PacketsAndFrames,
    Packet,
    PacketTags,
    PacketSideDataList,
    PacketSideData,
    PixelFormats,
    PixelFormat,
    PixelFormatFlags,
    PixelFormatComponents,
    PixelFormatComponent,
    ProgramStreamDisposition,
    ProgramStreamTags,
    Program,
    ProgramStreams,
    ProgramStream,
    ProgramTags,
    ProgramVersion,
    Programs,
    StreamGroups,
    StreamGroup,
    StreamGroupTags,
    StreamGroupDisposition,
    StreamGroupComponents,
    StreamGroupComponent,
    StreamGroupSubcomponents,
    StreamGroupSubcomponent,
    StreamGroupStreams,
    StreamGroupStream,
    StreamGroupStreamDisposition,
    StreamGroupStreamTags,
    StreamDisposition,
    Streams,
    Stream,
    StreamTags,
    StreamSideDataList,
    StreamSideData,
    Subtitle,
}

const N_SEC: usize = Sec::Subtitle as usize + 1;

const ARRAY: u8 = 1;
const WRAPPER: u8 = 2;
/// Keys are not fixed (tags, side data).
const VARIABLE: u8 = 4;
/// The elements carry a type (side data).
const TYPED: u8 = 8;
/// The elements of this array say what they are (`packets_and_frames`).
const NUMBERED_BY_TYPE: u8 = 16;

pub struct Def {
    pub id: Sec,
    pub name: &'static str,
    pub unique: &'static str,
    pub element: &'static str,
    flags: u8,
    children: &'static [Sec],
}

const fn def(
    id: Sec,
    name: &'static str,
    unique: &'static str,
    element: &'static str,
    flags: u8,
    children: &'static [Sec],
) -> Def {
    Def { id, name, unique, element, flags, children }
}

static DEFS: [Def; N_SEC] = [
    def(
        Sec::Root,
        "root",
        "",
        "",
        WRAPPER,
        &[
            Sec::Chapters,
            Sec::Format,
            Sec::Frames,
            Sec::Programs,
            Sec::StreamGroups,
            Sec::Streams,
            Sec::Packets,
            Sec::Error,
            Sec::ProgramVersion,
            Sec::LibraryVersions,
            Sec::PixelFormats,
        ],
    ),
    def(Sec::Chapters, "chapters", "", "", ARRAY, &[Sec::Chapter]),
    def(Sec::Chapter, "chapter", "", "", 0, &[Sec::ChapterTags]),
    def(Sec::ChapterTags, "tags", "chapter_tags", "tag", VARIABLE, &[]),
    def(Sec::Error, "error", "", "", 0, &[]),
    def(Sec::Format, "format", "", "", 0, &[Sec::FormatTags]),
    def(Sec::FormatTags, "tags", "format_tags", "tag", VARIABLE, &[]),
    def(Sec::Frames, "frames", "", "", ARRAY, &[Sec::Frame, Sec::Subtitle]),
    def(Sec::Frame, "frame", "", "", 0, &[Sec::FrameTags, Sec::FrameSideDataList]),
    def(Sec::FrameTags, "tags", "frame_tags", "tag", VARIABLE, &[]),
    def(Sec::FrameSideDataList, "side_data_list", "frame_side_data_list", "side_data", ARRAY, &[Sec::FrameSideData]),
    def(Sec::FrameSideData, "side_data", "frame_side_data", "side_datum", VARIABLE | TYPED, &[]),
    def(Sec::LibraryVersions, "library_versions", "", "", ARRAY, &[Sec::LibraryVersion]),
    def(Sec::LibraryVersion, "library_version", "", "", 0, &[]),
    def(Sec::Packets, "packets", "", "", ARRAY, &[Sec::Packet]),
    def(
        Sec::PacketsAndFrames,
        "packets_and_frames",
        "",
        "",
        ARRAY | NUMBERED_BY_TYPE,
        &[Sec::Packet, Sec::Frame, Sec::Subtitle],
    ),
    def(Sec::Packet, "packet", "", "", 0, &[Sec::PacketTags, Sec::PacketSideDataList]),
    def(Sec::PacketTags, "tags", "packet_tags", "tag", VARIABLE, &[]),
    def(Sec::PacketSideDataList, "side_data_list", "packet_side_data_list", "side_data", ARRAY, &[Sec::PacketSideData]),
    def(Sec::PacketSideData, "side_data", "packet_side_data", "side_datum", VARIABLE | TYPED, &[]),
    def(Sec::PixelFormats, "pixel_formats", "", "", ARRAY, &[Sec::PixelFormat]),
    def(Sec::PixelFormat, "pixel_format", "", "", 0, &[Sec::PixelFormatFlags, Sec::PixelFormatComponents]),
    def(Sec::PixelFormatFlags, "flags", "pixel_format_flags", "", 0, &[]),
    def(Sec::PixelFormatComponents, "components", "pixel_format_components", "", ARRAY, &[Sec::PixelFormatComponent]),
    def(Sec::PixelFormatComponent, "component", "", "", 0, &[]),
    def(Sec::ProgramStreamDisposition, "disposition", "program_stream_disposition", "", 0, &[]),
    def(Sec::ProgramStreamTags, "tags", "program_stream_tags", "tag", VARIABLE, &[]),
    def(Sec::Program, "program", "", "", 0, &[Sec::ProgramTags, Sec::ProgramStreams]),
    def(Sec::ProgramStreams, "streams", "program_streams", "", ARRAY, &[Sec::ProgramStream]),
    def(
        Sec::ProgramStream,
        "stream",
        "program_stream",
        "",
        0,
        &[Sec::ProgramStreamDisposition, Sec::ProgramStreamTags],
    ),
    def(Sec::ProgramTags, "tags", "program_tags", "tag", VARIABLE, &[]),
    def(Sec::ProgramVersion, "program_version", "", "", 0, &[]),
    def(Sec::Programs, "programs", "", "", ARRAY, &[Sec::Program]),
    def(Sec::StreamGroups, "stream_groups", "", "", ARRAY, &[Sec::StreamGroup]),
    def(
        Sec::StreamGroup,
        "stream_group",
        "",
        "",
        0,
        &[Sec::StreamGroupTags, Sec::StreamGroupDisposition, Sec::StreamGroupComponents, Sec::StreamGroupStreams],
    ),
    def(Sec::StreamGroupTags, "tags", "stream_group_tags", "tag", VARIABLE, &[]),
    def(Sec::StreamGroupDisposition, "disposition", "stream_group_disposition", "", 0, &[]),
    def(
        Sec::StreamGroupComponents,
        "components",
        "stream_group_components",
        "component",
        ARRAY,
        &[Sec::StreamGroupComponent],
    ),
    def(
        Sec::StreamGroupComponent,
        "component",
        "stream_group_component",
        "component_entry",
        VARIABLE | TYPED,
        &[Sec::StreamGroupSubcomponents],
    ),
    def(Sec::StreamGroupSubcomponents, "subcomponents", "", "subcomponent", ARRAY, &[Sec::StreamGroupSubcomponent]),
    def(Sec::StreamGroupSubcomponent, "subcomponent", "", "subcomponent_entry", VARIABLE | TYPED, &[]),
    def(Sec::StreamGroupStreams, "streams", "stream_group_streams", "", ARRAY, &[Sec::StreamGroupStream]),
    def(
        Sec::StreamGroupStream,
        "stream",
        "stream_group_stream",
        "",
        0,
        &[Sec::StreamGroupStreamDisposition, Sec::StreamGroupStreamTags],
    ),
    def(Sec::StreamGroupStreamDisposition, "disposition", "stream_group_stream_disposition", "", 0, &[]),
    def(Sec::StreamGroupStreamTags, "tags", "stream_group_stream_tags", "tag", VARIABLE, &[]),
    def(Sec::StreamDisposition, "disposition", "stream_disposition", "", 0, &[]),
    def(Sec::Streams, "streams", "", "", ARRAY, &[Sec::Stream]),
    def(Sec::Stream, "stream", "", "", 0, &[Sec::StreamDisposition, Sec::StreamTags, Sec::StreamSideDataList]),
    def(Sec::StreamTags, "tags", "stream_tags", "tag", VARIABLE, &[]),
    def(Sec::StreamSideDataList, "side_data_list", "stream_side_data_list", "side_data", ARRAY, &[Sec::StreamSideData]),
    def(Sec::StreamSideData, "side_data", "stream_side_data", "side_datum", VARIABLE | TYPED, &[]),
    def(Sec::Subtitle, "subtitle", "", "", 0, &[]),
];

impl Sec {
    pub fn def(self) -> &'static Def {
        &DEFS[self as usize]
    }
    fn is(self, flag: u8) -> bool {
        self.def().flags & flag != 0
    }
    fn container(self) -> bool {
        self.is(ARRAY | WRAPPER)
    }
}

/// What `-show_format`, `-show_entries ...` and friends select.
#[derive(Clone, Debug)]
pub struct Selection {
    all: [bool; N_SEC],
    entries: Vec<Vec<String>>,
}

impl Default for Selection {
    fn default() -> Selection {
        Selection { all: [false; N_SEC], entries: vec![Vec::new(); N_SEC] }
    }
}

impl Selection {
    /// Show everything of a section and of the sections below it (`-show_streams`).
    pub fn show_all(&mut self, sec: Sec) {
        self.all[sec as usize] = true;
        for c in sec.def().children {
            self.show_all(*c);
        }
    }
    /// `-show_entries` argument. Returns the name of a section that does not exist.
    pub fn parse_entries(&mut self, spec: &str) -> Result<(), String> {
        for part in spec.split(':') {
            let part = part.trim_matches(|c: char| c == ' ' || c == '\t' || c == '\n');
            let (name, keys) = match part.split_once('=') {
                Some((n, k)) => (n.trim(), Some(k)),
                None => (part, None),
            };
            let list: Vec<&str> = keys.unwrap_or("").split(',').map(str::trim).filter(|k| !k.is_empty()).collect();
            let mut found = false;
            for d in DEFS.iter() {
                if d.name != name && (d.unique.is_empty() || d.unique != name) {
                    continue;
                }
                found = true;
                match keys {
                    // the section and everything below it
                    None => self.show_all(d.id),
                    // only these entries; `section=` alone selects nothing
                    Some(_) => {
                        self.all[d.id as usize] = false;
                        for k in &list {
                            self.entries[d.id as usize].push(k.to_string());
                        }
                    }
                }
            }
            if !found {
                return Err(name.to_string());
            }
        }
        Ok(())
    }
    /// Is anything of this section, or of a section below it, to be shown?
    pub fn wants(&self, sec: Sec) -> bool {
        self.all[sec as usize]
            || !self.entries[sec as usize].is_empty()
            || sec.def().children.iter().any(|c| self.wants(*c))
    }
    fn field(&self, sec: Sec, key: &str) -> bool {
        self.all[sec as usize] || self.entries[sec as usize].iter().any(|e| e.eq_ignore_ascii_case(key))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Default,
    Compact,
    Flat,
    Ini,
    Json,
    Xml,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Escape {
    C,
    Csv,
    None,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unit {
    None,
    Second,
    Hertz,
    Byte,
    BitPerSecond,
}

/// `-unit`, `-prefix`, `-sexagesimal`, `-byte_binary_prefix`, `-show_optional_fields`.
#[derive(Clone, Copy, Debug, Default)]
pub struct ValueOptions {
    pub unit: bool,
    pub prefix: bool,
    pub sexagesimal: bool,
    pub byte_binary_prefix: bool,
    /// None = automatic (the writer decides), Some(false) = never, Some(true) = always.
    pub optional_fields: Option<bool>,
}

struct Level {
    sec: Sec,
    nb_item: usize,
    /// default / compact: key prefix; flat / ini: section path
    prefix: String,
    nested: bool,
}

pub struct Writer<'a> {
    out: Box<dyn Write + 'a>,
    kind: Kind,
    sel: &'a Selection,
    pub values: ValueOptions,
    levels: Vec<Level>,
    compact_nested: Vec<bool>,
    nb_packet: usize,
    nb_frame: usize,
    nb_subtitle: usize,
    // default
    nokey: bool,
    noprint_wrappers: bool,
    // compact / csv
    sep: String,
    escape: Escape,
    print_section: bool,
    // flat / ini
    hierarchical: bool,
    // json
    compact: bool,
    indent: usize,
    // xml
    within_tag: bool,
    fully_qualified: bool,
    failed: bool,
    broken_pipe: bool,
}

fn bool_opt(v: &str) -> Option<bool> {
    match v.to_ascii_lowercase().as_str() {
        "true" | "y" | "yes" | "on" | "enable" => Some(true),
        "false" | "n" | "no" | "off" | "disable" => Some(false),
        _ => match v.trim_start().parse::<i64>() {
            Ok(0) => Some(false),
            Ok(1) => Some(true),
            _ => None,
        },
    }
}

/// Split `a=1:b=x` with `\` escapes and `'` quotes, as ffmpeg's option strings.
fn split_opts(s: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut parts = Vec::new();
    let mut chars = s.chars();
    let mut quoted = false;
    while let Some(c) = chars.next() {
        match c {
            '\\' if !quoted => {
                if let Some(n) = chars.next() {
                    cur.push(n);
                }
            }
            '\'' => quoted = !quoted,
            ':' if !quoted => parts.push(std::mem::take(&mut cur)),
            c => cur.push(c),
        }
    }
    parts.push(cur);
    for p in parts {
        if p.is_empty() {
            continue;
        }
        match p.split_once('=') {
            Some((k, v)) => out.push((k.to_string(), v.to_string())),
            None => out.push((p, String::new())),
        }
    }
    out
}

impl<'a> Writer<'a> {
    /// `spec` is the argument of `-of`: `json`, `csv=p=0`, `default=nw=1:nk=1`...
    pub fn new(spec: &str, sel: &'a Selection, values: ValueOptions, out: Box<dyn Write + 'a>) -> Result<Self, String> {
        let (name, opts) = match spec.split_once('=') {
            Some((n, o)) => (n, o),
            None => (spec, ""),
        };
        let kind = match name {
            "default" => Kind::Default,
            "compact" | "csv" => Kind::Compact,
            "flat" => Kind::Flat,
            "ini" => Kind::Ini,
            "json" => Kind::Json,
            "xml" => Kind::Xml,
            _ => return Err(format!("Unknown output format with name '{name}'")),
        };
        let csv = name == "csv";
        let mut w = Writer {
            out,
            kind,
            sel,
            values,
            levels: Vec::new(),
            compact_nested: Vec::new(),
            nb_packet: 0,
            nb_frame: 0,
            nb_subtitle: 0,
            nokey: csv,
            noprint_wrappers: false,
            sep: if csv {
                ",".into()
            } else if kind == Kind::Flat {
                ".".into()
            } else {
                "|".into()
            },
            escape: if csv { Escape::Csv } else { Escape::C },
            print_section: true,
            hierarchical: true,
            compact: false,
            indent: 0,
            within_tag: false,
            fully_qualified: false,
            failed: false,
            broken_pipe: false,
        };
        for (k, v) in split_opts(opts) {
            let ctx = format!("[{name} @ {:p}] ", sel as *const Selection);
            let flag = || {
                bool_opt(&v).ok_or_else(|| {
                    format!(
                        "{ctx}Unable to parse \"{k}\" option value \"{v}\" as boolean\n{ctx}Failed to set option '{k}' with value '{v}' provided to textformat context"
                    )
                })
            };
            let known = match (kind, k.as_str()) {
                (Kind::Default, "noprint_wrappers" | "nw") => {
                    w.noprint_wrappers = flag()?;
                    true
                }
                (Kind::Default | Kind::Compact, "nokey" | "nk") => {
                    w.nokey = flag()?;
                    true
                }
                (Kind::Compact, "item_sep" | "s") => {
                    if v.is_empty() {
                        return Err(format!(
                            "[{name} @ {:p}] Failed to parse option string '{opts}' provided to textformat context",
                            sel as *const Selection
                        ));
                    }
                    if v.chars().count() != 1 {
                        return Err(format!(
                            "{ctx}Item separator '{v}' specified, but must contain a single character"
                        ));
                    }
                    w.sep = v.clone();
                    true
                }
                (Kind::Compact, "escape" | "e") => {
                    w.escape = match v.as_str() {
                        "c" => Escape::C,
                        "csv" => Escape::Csv,
                        "none" => Escape::None,
                        _ => {
                            return Err(format!(
                                "Unknown escape mode '{v}', valid escape modes are 'c', 'csv' and 'none'"
                            ))
                        }
                    };
                    true
                }
                (Kind::Compact, "print_section" | "p") => {
                    w.print_section = flag()?;
                    true
                }
                (Kind::Flat, "sep_char" | "s") => {
                    if v.chars().count() != 1 {
                        return Err(format!(
                            "{ctx}Item separator '{v}' specified, but must contain a single character"
                        ));
                    }
                    w.sep = v.clone();
                    true
                }
                (Kind::Flat | Kind::Ini, "hierarchical" | "h") => {
                    w.hierarchical = flag()?;
                    true
                }
                (Kind::Json, "compact" | "c") => {
                    w.compact = flag()?;
                    true
                }
                (Kind::Xml, "fully_qualified" | "q") => {
                    w.fully_qualified = flag()?;
                    true
                }
                (Kind::Xml, "xsd_strict" | "x") => {
                    if flag()? {
                        w.fully_qualified = true;
                    }
                    true
                }
                _ => false,
            };
            if !known {
                return Err(format!(
                    "[{name} @ {:p}] Failed to set option '{k}' with value '{v}' provided to textformat context",
                    sel as *const Selection
                ));
            }
        }
        Ok(w)
    }

    /// Is anything of this section selected?
    pub fn wants(&self, sec: Sec) -> bool {
        self.sel.wants(sec)
    }

    /// Did a write fail (closed pipe)? The caller stops producing output then.
    pub fn failed(&self) -> bool {
        self.failed
    }

    fn put(&mut self, s: &str) {
        if !self.failed {
            if let Err(e) = self.out.write_all(s.as_bytes()) {
                self.fail(&e);
            }
        }
    }

    fn fail(&mut self, e: &std::io::Error) {
        self.failed = true;
        self.broken_pipe = e.kind() == std::io::ErrorKind::BrokenPipe;
    }

    /// The reader of our output went away: a C program dies of SIGPIPE then.
    pub fn broken_pipe(&self) -> bool {
        self.broken_pipe
    }

    pub fn flush(&mut self) {
        if !self.failed {
            if let Err(e) = self.out.flush() {
                self.fail(&e);
            }
        }
    }

    fn optional_shown(&self) -> bool {
        match self.values.optional_fields {
            Some(v) => v,
            None => !matches!(self.kind, Kind::Json | Kind::Xml),
        }
    }

    fn cur(&self) -> &Level {
        self.levels.last().expect("field outside a section")
    }

    fn parent(&self) -> Option<&Level> {
        let n = self.levels.len();
        if n >= 2 {
            Some(&self.levels[n - 2])
        } else {
            None
        }
    }

    fn spaces(&mut self, levels: usize) {
        let s = " ".repeat(levels * 4);
        self.put(&s);
    }

    pub fn header(&mut self, sec: Sec) {
        self.header_typed(sec, "");
    }

    /// Open a section; `type_name` is the type of a side data element.
    pub fn header_typed(&mut self, sec: Sec, type_name: &str) {
        self.levels.push(Level { sec, nb_item: 0, prefix: String::new(), nested: false });
        let level = self.levels.len() - 1;
        let parent = self.parent().map(|p| (p.sec, p.nb_item, p.prefix.clone()));
        let d = sec.def();
        let elem = if d.element.is_empty() { d.name } else { d.element };
        match self.kind {
            Kind::Default => {
                let Some((psec, _, pprefix)) = parent else { return };
                if !psec.container() {
                    self.levels[level].prefix = format!("{pprefix}{}:", elem.to_ascii_uppercase());
                    self.levels[level].nested = true;
                    return;
                }
                if !sec.container() && !self.noprint_wrappers {
                    let s = format!("[{}]\n", d.name.to_ascii_uppercase());
                    self.put(&s);
                }
            }
            Kind::Compact => {
                let Some((psec, pn, pprefix)) = parent else { return };
                if sec.is(TYPED) || (!sec.is(ARRAY) && !psec.container()) {
                    let mut p = format!("{pprefix}{elem}");
                    if sec.is(TYPED) {
                        p.push('/');
                        for c in type_name.chars() {
                            p.push(if c.is_ascii_alphanumeric() { c.to_ascii_lowercase() } else { '_' });
                        }
                    }
                    p.push(':');
                    self.levels[level].prefix = p;
                    self.levels[level].nested = true;
                    if self.compact_nested.len() <= level {
                        self.compact_nested.resize(level + 1, false);
                    }
                    self.compact_nested[level] = true;
                    // the first field of a nested section continues the line of its parent
                    self.levels[level].nb_item = pn;
                } else {
                    if !psec.container() && pn > 0 {
                        let sep = self.sep.clone();
                        self.put(&sep);
                    }
                    if self.print_section && !sec.container() {
                        let s = format!("{}{}", d.name, self.sep);
                        self.put(&s);
                    }
                }
            }
            Kind::Flat => {
                let Some((psec, pn, pprefix)) = parent else { return };
                let mut p = pprefix;
                if self.hierarchical || !sec.container() {
                    p.push_str(d.name);
                    p.push_str(&self.sep);
                    if psec.is(ARRAY) {
                        let n = self.index_in_parent(psec, sec, pn);
                        p.push_str(&format!("{n}{}", self.sep));
                    }
                }
                self.levels[level].prefix = p;
            }
            Kind::Ini => {
                let Some((psec, pn, pprefix)) = parent else {
                    self.put("# ffprobe output\n\n");
                    return;
                };
                if pn > 0 {
                    self.put("\n");
                }
                let mut p = pprefix;
                if self.hierarchical || !sec.container() {
                    if !p.is_empty() {
                        p.push('.');
                    }
                    p.push_str(d.name);
                    if psec.is(ARRAY) {
                        let n = self.index_in_parent(psec, sec, pn);
                        p.push_str(&format!(".{n}"));
                    }
                }
                if !sec.container() {
                    let s = format!("[{p}]\n");
                    self.put(&s);
                }
                self.levels[level].prefix = p;
            }
            Kind::Json => {
                if let Some((_, pn, _)) = parent {
                    if pn > 0 {
                        self.put(",\n");
                    }
                }
                let start_end = if self.compact { " " } else { "\n" };
                if sec.is(WRAPPER) {
                    self.put("{\n");
                    self.indent += 1;
                } else {
                    let name = json_escape(d.name);
                    self.spaces(self.indent);
                    self.indent += 1;
                    let psec = parent.map(|p| p.0);
                    if sec.is(ARRAY) {
                        let s = format!("\"{name}\": [\n");
                        self.put(&s);
                    } else if psec.is_some_and(|p| !p.is(ARRAY)) {
                        let s = format!("\"{name}\": {{{start_end}");
                        self.put(&s);
                    } else {
                        let s = format!("{{{start_end}");
                        self.put(&s);
                        if psec.is_some_and(|p| p.is(NUMBERED_BY_TYPE)) {
                            if !self.compact {
                                self.spaces(self.indent);
                            }
                            let s = format!("\"type\": \"{name}\"");
                            self.put(&s);
                            self.levels[level].nb_item += 1;
                        }
                    }
                }
            }
            Kind::Xml => {
                let Some((psec, pn, _)) = parent else {
                    let q = if self.fully_qualified { "ffprobe:" } else { "" };
                    let ns = if self.fully_qualified {
                        " xmlns:xsi=\"http://www.w3.org/2001/XMLSchema-instance\" xmlns:ffprobe=\"http://www.ffmpeg.org/schema/ffprobe\" xsi:schemaLocation=\"http://www.ffmpeg.org/schema/ffprobe ffprobe.xsd\""
                    } else {
                        ""
                    };
                    let s = format!("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<{q}ffprobe{ns}>\n");
                    self.put(&s);
                    return;
                };
                if self.within_tag {
                    self.within_tag = false;
                    self.put(">\n");
                }
                if level == 1 && psec.is(WRAPPER) && pn > 0 {
                    self.put("\n");
                }
                self.indent += 1;
                self.spaces(self.indent);
                if sec.is(ARRAY | VARIABLE) {
                    let mut s = format!("<{}", d.name);
                    if sec.is(TYPED) {
                        s.push_str(&format!(" type=\"{}\"", xml_escape(type_name)));
                    }
                    s.push_str(">\n");
                    self.put(&s);
                } else {
                    let s = format!("<{} ", d.name);
                    self.put(&s);
                    self.within_tag = true;
                }
            }
        }
    }

    fn index_in_parent(&self, psec: Sec, sec: Sec, nb_item: usize) -> usize {
        if psec.is(NUMBERED_BY_TYPE) {
            match sec {
                Sec::Packet => self.nb_packet,
                Sec::Subtitle => self.nb_subtitle,
                _ => self.nb_frame,
            }
        } else {
            nb_item
        }
    }

    pub fn footer(&mut self) {
        let level = self.levels.len() - 1;
        let sec = self.levels[level].sec;
        let nested = self.levels[level].nested;
        let psec = self.parent().map(|p| p.sec);
        if level > 0 {
            self.levels[level - 1].nb_item += 1;
            if psec.is_some_and(|p| p.is(NUMBERED_BY_TYPE)) {
                match sec {
                    Sec::Packet => self.nb_packet += 1,
                    Sec::Subtitle => self.nb_subtitle += 1,
                    _ => self.nb_frame += 1,
                }
            }
        }
        let d = sec.def();
        let live = matches!(sec, Sec::Packet | Sec::Frame | Sec::Subtitle);
        match self.kind {
            Kind::Default => {
                if !self.noprint_wrappers && !nested && !sec.container() && level > 0 {
                    let s = format!("[/{}]\n", d.name.to_ascii_uppercase());
                    self.put(&s);
                }
            }
            Kind::Compact => {
                // ffprobe never clears its "nested" mark of a depth: once a nested section was
                // printed there (side data of a packet), later sections of that depth
                // (the streams of a program) do not end their line
                let nested = self.compact_nested.get(level).copied().unwrap_or(false);
                if !nested && !sec.container() && level > 0 {
                    self.put("\n");
                }
            }
            Kind::Flat | Kind::Ini => {}
            Kind::Json => {
                if sec.is(WRAPPER) {
                    self.indent -= 1;
                    self.put("\n}\n");
                } else if sec.is(ARRAY) {
                    self.put("\n");
                    self.indent -= 1;
                    self.spaces(self.indent);
                    self.put("]");
                } else {
                    self.put(if self.compact { " " } else { "\n" });
                    self.indent -= 1;
                    if !self.compact {
                        self.spaces(self.indent);
                    }
                    self.put("}");
                }
            }
            Kind::Xml => {
                if level == 0 {
                    let q = if self.fully_qualified { "ffprobe:" } else { "" };
                    let s = format!("</{q}ffprobe>\n");
                    self.put(&s);
                } else if self.within_tag {
                    self.within_tag = false;
                    self.put("/>\n");
                    self.indent -= 1;
                } else {
                    self.spaces(self.indent);
                    let s = format!("</{}>\n", d.name);
                    self.put(&s);
                    self.indent -= 1;
                }
            }
        }
        self.levels.pop();
        // packets and frames go out as they are read, so that the output can be followed
        if self.levels.is_empty() || live {
            self.flush();
        }
    }

    fn shown(&self, key: &str) -> bool {
        self.sel.field(self.cur().sec, key)
    }

    fn field(&mut self, key: &str, text: &str, is_int: bool) {
        // ffprobe 8 prints no field at all with `-show_optional_fields never`
        if !self.shown(key) || self.values.optional_fields == Some(false) {
            return;
        }
        let level = self.levels.len() - 1;
        let nb = self.levels[level].nb_item;
        let sec = self.levels[level].sec;
        let prefix = self.levels[level].prefix.clone();
        let line = match self.kind {
            Kind::Default => {
                if self.nokey {
                    format!("{text}\n")
                } else {
                    format!("{prefix}{key}={text}\n")
                }
            }
            Kind::Compact => {
                let mut s = String::new();
                if nb > 0 {
                    s.push_str(&self.sep);
                }
                if !self.nokey {
                    s.push_str(&format!("{prefix}{key}="));
                }
                if is_int {
                    s.push_str(text);
                } else {
                    s.push_str(&self.compact_escape(text));
                }
                s
            }
            Kind::Flat => {
                let key: String = key.chars().map(|c| if c.is_ascii_alphanumeric() { c } else { '_' }).collect();
                if is_int {
                    format!("{prefix}{key}={text}\n")
                } else {
                    format!("{prefix}{key}=\"{}\"\n", flat_escape(text))
                }
            }
            Kind::Ini => {
                if is_int {
                    format!("{key}={text}\n")
                } else {
                    format!("{}={}\n", ini_escape(key), ini_escape(text))
                }
            }
            Kind::Json => {
                let mut s = String::new();
                if nb > 0 {
                    s.push_str(if self.compact { ", " } else { ",\n" });
                }
                if !self.compact {
                    s.push_str(&" ".repeat(self.indent * 4));
                }
                if is_int {
                    s.push_str(&format!("\"{}\": {text}", json_escape(key)));
                } else {
                    s.push_str(&format!("\"{}\": \"{}\"", json_escape(key), json_escape(text)));
                }
                s
            }
            Kind::Xml => {
                if sec.is(VARIABLE) {
                    let d = sec.def();
                    format!(
                        "{}<{} key=\"{}\" value=\"{}\"/>\n",
                        " ".repeat((self.indent + 1) * 4),
                        d.element,
                        xml_escape(key),
                        xml_escape(text)
                    )
                } else {
                    format!("{}{key}=\"{}\"", if nb > 0 { " " } else { "" }, xml_escape(text))
                }
            }
        };
        self.put(&line);
        self.levels[level].nb_item += 1;
    }

    fn compact_escape(&self, s: &str) -> String {
        let sep = self.sep.chars().next().unwrap_or('|');
        match self.escape {
            Escape::None => s.to_string(),
            Escape::C => {
                let mut o = String::with_capacity(s.len());
                for c in s.chars() {
                    match c {
                        '\u{8}' => o.push_str("\\b"),
                        '\u{c}' => o.push_str("\\f"),
                        '\n' => o.push_str("\\n"),
                        '\r' => o.push_str("\\r"),
                        '\t' => o.push_str("\\t"),
                        '\\' => o.push_str("\\\\"),
                        c if c == sep => {
                            o.push('\\');
                            o.push(c);
                        }
                        c => o.push(c),
                    }
                }
                o
            }
            Escape::Csv => {
                if s.chars().any(|c| c == sep || matches!(c, '"' | '\n' | '\r')) {
                    format!("\"{}\"", s.replace('"', "\"\""))
                } else {
                    s.to_string()
                }
            }
        }
    }

    pub fn int(&mut self, key: &str, v: i64) {
        self.field(key, &v.to_string(), true);
    }

    pub fn str(&mut self, key: &str, v: &str) {
        self.field(key, v, false);
    }

    /// A value that is not available (`N/A`, `unknown`): left out by json and xml.
    pub fn opt(&mut self, key: &str, v: &str) {
        if self.optional_shown() {
            self.field(key, v, false);
        }
    }

    pub fn q(&mut self, key: &str, r: Rational, sep: char) {
        self.field(key, &format!("{}{sep}{}", r.num, r.den), false);
    }

    /// A number with a unit (`-unit`, `-prefix`, `-sexagesimal`, `-byte_binary_prefix`).
    pub fn val(&mut self, key: &str, v: i64, unit: Unit) {
        let s = self.value_string(v as f64, false, unit);
        self.field(key, &s, false);
    }

    fn value_string(&self, mut v: f64, float: bool, unit: Unit) -> String {
        let o = &self.values;
        if unit == Unit::Second && o.sexagesimal {
            let mut secs = v;
            let mut mins = (secs as i64) / 60;
            secs -= (mins * 60) as f64;
            let hours = mins / 60;
            mins %= 60;
            return format!("{hours}:{mins:02}:{secs:09.6}");
        }
        let mut prefix = "";
        if o.prefix && v > 1.0 {
            // ffprobe 8 never takes this branch: its test for the byte unit does not match
            if unit == Unit::Byte && o.byte_binary_prefix && false {
                const P: [&str; 6] = ["", "Ki", "Mi", "Gi", "Ti", "Pi"];
                let i = ((v.log2() as i64) / 10).clamp(0, 5) as usize;
                v /= 2f64.powi(i as i32 * 10);
                prefix = P[i];
            } else {
                const P: [&str; 6] = ["", "K", "M", "G", "T", "P"];
                let i = ((v.log10() as i64) / 3).clamp(0, 5) as usize;
                v /= 10f64.powi(i as i32 * 3);
                prefix = P[i];
            }
        }
        let mut s =
            if float || (o.prefix && v != (v as i64) as f64) { format!("{v:.6}") } else { format!("{}", v as i64) };
        let unit_name = match unit {
            Unit::None => "",
            Unit::Second => "s",
            Unit::Hertz => "Hz",
            Unit::Byte => "byte",
            Unit::BitPerSecond => "bit/s",
        };
        if !prefix.is_empty() || o.unit {
            s.push(' ');
        }
        s.push_str(prefix);
        if o.unit {
            s.push_str(unit_name);
        }
        s
    }

    /// A time in seconds; `None` prints `N/A`.
    pub fn time(&mut self, key: &str, ts: Option<i64>, tb: Rational) {
        match ts {
            None => self.opt(key, "N/A"),
            Some(t) => {
                let d = t as f64 * (tb.num as f64 / tb.den as f64);
                let s = self.value_string(d, true, Unit::Second);
                self.field(key, &s, false);
            }
        }
    }

    /// A timestamp; `None` prints `N/A`.
    pub fn ts(&mut self, key: &str, ts: Option<i64>) {
        match ts {
            None => self.opt(key, "N/A"),
            Some(t) => self.int(key, t),
        }
    }
}

fn json_escape(s: &str) -> String {
    let mut o = String::with_capacity(s.len() + 2);
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\u{8}' => o.push_str("\\b"),
            '\u{c}' => o.push_str("\\f"),
            '\n' => o.push_str("\\n"),
            '\r' => o.push_str("\\r"),
            '\t' => o.push_str("\\t"),
            c if (c as u32) < 0x20 => o.push_str(&format!("\\u00{:02x}", c as u32)),
            c => o.push(c),
        }
    }
    o
}

fn xml_escape(s: &str) -> String {
    let mut o = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '<' => o.push_str("&lt;"),
            '>' => o.push_str("&gt;"),
            '&' => o.push_str("&amp;"),
            '"' => o.push_str("&quot;"),
            '\'' => o.push_str("&apos;"),
            c => o.push(c),
        }
    }
    o
}

fn flat_escape(s: &str) -> String {
    let mut o = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '\n' => o.push_str("\\n"),
            '\r' => o.push_str("\\r"),
            '\\' => o.push_str("\\\\"),
            '"' => o.push_str("\\\""),
            '`' => o.push_str("\\`"),
            '$' => o.push_str("\\$"),
            c => o.push(c),
        }
    }
    o
}

fn ini_escape(s: &str) -> String {
    let mut o = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '\u{8}' => o.push_str("\\b"),
            '\u{c}' => o.push_str("\\f"),
            '\n' => o.push_str("\\n"),
            '\r' => o.push_str("\\r"),
            '\t' => o.push_str("\\t"),
            '\\' | '#' | '=' | ':' => {
                o.push('\\');
                o.push(c);
            }
            c if (c as u32) < 32 => o.push_str(&format!("\\x00{:02x}", c as u32)),
            c => o.push(c),
        }
    }
    o
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::rc::Rc;

    #[derive(Clone, Default)]
    struct Sink(Rc<RefCell<Vec<u8>>>);

    impl Write for Sink {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.0.borrow_mut().extend_from_slice(buf);
            Ok(buf.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    /// A format with two tags and two streams (the second with a disposition), in `spec`.
    fn render(spec: &str, entries: Option<&str>) -> String {
        let mut sel = Selection::default();
        match entries {
            Some(e) => sel.parse_entries(e).unwrap(),
            None => {
                sel.show_all(Sec::Streams);
                sel.show_all(Sec::Format);
            }
        }
        let sink = Sink::default();
        {
            let mut w = Writer::new(spec, &sel, ValueOptions::default(), Box::new(sink.clone())).unwrap();
            // the caller opens a section only when something of it is selected
            w.header(Sec::Root);
            if w.wants(Sec::Streams) {
                w.header(Sec::Streams);
                for (i, name) in ["h264", "aac"].iter().enumerate() {
                    w.header(Sec::Stream);
                    w.int("index", i as i64);
                    w.str("codec_name", name);
                    w.opt("id", "N/A");
                    if w.wants(Sec::StreamDisposition) {
                        w.header(Sec::StreamDisposition);
                        w.int("default", 1);
                        w.footer();
                    }
                    w.footer();
                }
                w.footer();
            }
            if w.wants(Sec::Format) {
                w.header(Sec::Format);
                w.str("filename", "a b.mp4");
                w.val("size", 1500, Unit::Byte);
                if w.wants(Sec::FormatTags) {
                    w.header(Sec::FormatTags);
                    w.str("title", "x=1, \"y\"");
                    w.footer();
                }
                w.footer();
            }
            w.footer();
            w.flush();
        }
        let bytes = sink.0.borrow().clone();
        String::from_utf8(bytes).unwrap()
    }

    #[test]
    fn default_writer_layout() {
        assert_eq!(
            render("default", None),
            "[STREAM]\nindex=0\ncodec_name=h264\nid=N/A\nDISPOSITION:default=1\n[/STREAM]\n\
             [STREAM]\nindex=1\ncodec_name=aac\nid=N/A\nDISPOSITION:default=1\n[/STREAM]\n\
             [FORMAT]\nfilename=a b.mp4\nsize=1500\nTAG:title=x=1, \"y\"\n[/FORMAT]\n"
        );
        assert_eq!(render("default=nw=1:nk=1", Some("format=size")), "1500\n");
    }

    #[test]
    fn compact_and_csv_layout() {
        assert_eq!(
            render("compact", None),
            "stream|index=0|codec_name=h264|id=N/A|disposition:default=1\n\
             stream|index=1|codec_name=aac|id=N/A|disposition:default=1\n\
             format|filename=a b.mp4|size=1500|tag:title=x=1, \"y\"\n"
        );
        assert_eq!(
            render("csv", None),
            "stream,0,h264,N/A,1\nstream,1,aac,N/A,1\nformat,a b.mp4,1500,\"x=1, \"\"y\"\"\"\n"
        );
        assert_eq!(render("csv=p=0", Some("stream=codec_name")), "h264\naac\n");
        assert_eq!(render("csv=p=0:s=x", Some("stream=index,codec_name")), "0xh264\n1xaac\n");
    }

    #[test]
    fn flat_and_ini_layout() {
        assert_eq!(
            render("flat", None),
            "streams.stream.0.index=0\nstreams.stream.0.codec_name=\"h264\"\nstreams.stream.0.id=\"N/A\"\n\
             streams.stream.0.disposition.default=1\n\
             streams.stream.1.index=1\nstreams.stream.1.codec_name=\"aac\"\nstreams.stream.1.id=\"N/A\"\n\
             streams.stream.1.disposition.default=1\n\
             format.filename=\"a b.mp4\"\nformat.size=\"1500\"\nformat.tags.title=\"x=1, \\\"y\\\"\"\n"
        );
        assert_eq!(
            render("ini", Some("format=filename:format_tags")),
            "# ffprobe output\n\n[format]\nfilename=a b.mp4\n\n[format.tags]\ntitle=x\\=1, \"y\"\n"
        );
    }

    #[test]
    fn json_layout_and_optional_fields() {
        // `id` is optional: json leaves it out
        assert_eq!(
            render("json", Some("stream=index,id:format=size")),
            "{\n    \"streams\": [\n        {\n            \"index\": 0\n        },\n        {\n            \"index\": 1\n        }\n    ],\n    \"format\": {\n        \"size\": \"1500\"\n    }\n}\n"
        );
        assert_eq!(
            render("json=c=1", Some("stream=index:format=size")),
            "{\n    \"streams\": [\n        { \"index\": 0 },\n        { \"index\": 1 }\n    ],\n    \"format\": { \"size\": \"1500\" }\n}\n"
        );
    }

    #[test]
    fn xml_layout() {
        assert_eq!(
            render("xml", Some("stream=index,codec_name:format=filename:format_tags")),
            "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<ffprobe>\n    <streams>\n        <stream index=\"0\" codec_name=\"h264\"/>\n        <stream index=\"1\" codec_name=\"aac\"/>\n    </streams>\n\n    <format filename=\"a b.mp4\">\n        <tags>\n            <tag key=\"title\" value=\"x=1, &quot;y&quot;\"/>\n        </tags>\n    </format>\n</ffprobe>\n"
        );
    }

    #[test]
    fn entries_follow_ffprobe() {
        let mut sel = Selection::default();
        // blanks around the parts are ignored; `section=` selects the section with no field
        sel.parse_entries("stream=codec_name : format=duration").unwrap();
        assert!(sel.wants(Sec::Stream) && sel.wants(Sec::Format));
        assert_eq!(sel.parse_entries(":format=duration"), Err(String::new()));
        assert_eq!(sel.parse_entries("FORMAT=duration"), Err("FORMAT".into()));
        // `stream` names the streams of programs too
        let mut sel = Selection::default();
        sel.parse_entries("stream=index").unwrap();
        assert!(sel.wants(Sec::ProgramStream));
    }

    #[test]
    fn writer_options_are_checked() {
        let sel = Selection::default();
        let make = |spec: &str| Writer::new(spec, &sel, ValueOptions::default(), Box::new(Sink::default())).map(|_| ());
        assert!(make("json=compact=1").is_ok());
        assert!(make("default=nw=yes:nk=on").is_ok());
        assert_eq!(make("nosuch").unwrap_err(), "Unknown output format with name 'nosuch'");
        assert!(make("json=x=1")
            .unwrap_err()
            .ends_with("Failed to set option 'x' with value '1' provided to textformat context"));
        assert!(make("default=nw=2").unwrap_err().contains("Unable to parse \"nw\" option value \"2\" as boolean"));
        assert!(make("csv=s=ab")
            .unwrap_err()
            .ends_with("Item separator 'ab' specified, but must contain a single character"));
        assert_eq!(bool_opt("TRUE"), Some(true));
        assert_eq!(bool_opt(" 1"), Some(true));
        assert_eq!(bool_opt("0x1"), None);
    }
}
