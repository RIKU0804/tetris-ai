//! Minimal zero-dependency JSON parser (the app-control policy blocks serde's
//! build-script chain, so we hand-roll just enough JSON to speak TBP).

#[derive(Debug, Clone)]
pub enum Json {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<Json>),
    Obj(Vec<(String, Json)>),
}

impl Json {
    pub fn get(&self, key: &str) -> Option<&Json> {
        if let Json::Obj(v) = self {
            v.iter().find(|(k, _)| k == key).map(|(_, x)| x)
        } else {
            None
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        if let Json::Str(s) = self {
            Some(s)
        } else {
            None
        }
    }
    pub fn as_i64(&self) -> Option<i64> {
        if let Json::Num(n) = self {
            Some(*n as i64)
        } else {
            None
        }
    }
    pub fn as_f64(&self) -> f64 {
        if let Json::Num(n) = self {
            *n
        } else {
            0.0
        }
    }
    pub fn as_bool(&self) -> Option<bool> {
        if let Json::Bool(b) = self {
            Some(*b)
        } else {
            None
        }
    }
    pub fn as_arr(&self) -> Option<&Vec<Json>> {
        if let Json::Arr(a) = self {
            Some(a)
        } else {
            None
        }
    }
    pub fn is_null(&self) -> bool {
        matches!(self, Json::Null)
    }
}

pub fn parse(s: &str) -> Option<Json> {
    let s = s.strip_prefix('\u{feff}').unwrap_or(s); // tolerate a leading BOM
    let b = s.as_bytes();
    let mut i = 0;
    let v = parse_value(b, &mut i)?;
    Some(v)
}

fn skip_ws(b: &[u8], i: &mut usize) {
    while *i < b.len() && matches!(b[*i], b' ' | b'\n' | b'\t' | b'\r') {
        *i += 1;
    }
}

fn parse_value(b: &[u8], i: &mut usize) -> Option<Json> {
    skip_ws(b, i);
    if *i >= b.len() {
        return None;
    }
    match b[*i] {
        b'{' => parse_object(b, i),
        b'[' => parse_array(b, i),
        b'"' => parse_string(b, i).map(Json::Str),
        b't' => parse_lit(b, i, "true", Json::Bool(true)),
        b'f' => parse_lit(b, i, "false", Json::Bool(false)),
        b'n' => parse_lit(b, i, "null", Json::Null),
        _ => parse_number(b, i),
    }
}

fn parse_lit(b: &[u8], i: &mut usize, lit: &str, val: Json) -> Option<Json> {
    let l = lit.as_bytes();
    if *i + l.len() <= b.len() && &b[*i..*i + l.len()] == l {
        *i += l.len();
        Some(val)
    } else {
        None
    }
}

fn parse_number(b: &[u8], i: &mut usize) -> Option<Json> {
    let start = *i;
    while *i < b.len()
        && matches!(b[*i], b'0'..=b'9' | b'-' | b'+' | b'.' | b'e' | b'E')
    {
        *i += 1;
    }
    std::str::from_utf8(&b[start..*i])
        .ok()?
        .parse::<f64>()
        .ok()
        .map(Json::Num)
}

fn parse_string(b: &[u8], i: &mut usize) -> Option<String> {
    *i += 1; // opening quote
    let mut out = String::new();
    while *i < b.len() {
        let c = b[*i];
        *i += 1;
        match c {
            b'"' => return Some(out),
            b'\\' => {
                if *i >= b.len() {
                    return None;
                }
                let e = b[*i];
                *i += 1;
                match e {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'n' => out.push('\n'),
                    b't' => out.push('\t'),
                    b'r' => out.push('\r'),
                    b'b' => out.push('\u{8}'),
                    b'f' => out.push('\u{c}'),
                    b'u' => {
                        if *i + 4 > b.len() {
                            return None;
                        }
                        let hex = std::str::from_utf8(&b[*i..*i + 4]).ok()?;
                        let code = u32::from_str_radix(hex, 16).ok()?;
                        out.push(char::from_u32(code).unwrap_or('\u{fffd}'));
                        *i += 4;
                    }
                    _ => return None,
                }
            }
            _ => out.push(c as char),
        }
    }
    None
}

fn parse_array(b: &[u8], i: &mut usize) -> Option<Json> {
    *i += 1; // [
    let mut arr = Vec::new();
    skip_ws(b, i);
    if *i < b.len() && b[*i] == b']' {
        *i += 1;
        return Some(Json::Arr(arr));
    }
    loop {
        let v = parse_value(b, i)?;
        arr.push(v);
        skip_ws(b, i);
        if *i >= b.len() {
            return None;
        }
        match b[*i] {
            b',' => {
                *i += 1;
            }
            b']' => {
                *i += 1;
                return Some(Json::Arr(arr));
            }
            _ => return None,
        }
    }
}

fn parse_object(b: &[u8], i: &mut usize) -> Option<Json> {
    *i += 1; // {
    let mut obj = Vec::new();
    skip_ws(b, i);
    if *i < b.len() && b[*i] == b'}' {
        *i += 1;
        return Some(Json::Obj(obj));
    }
    loop {
        skip_ws(b, i);
        if *i >= b.len() || b[*i] != b'"' {
            return None;
        }
        let key = parse_string(b, i)?;
        skip_ws(b, i);
        if *i >= b.len() || b[*i] != b':' {
            return None;
        }
        *i += 1;
        let v = parse_value(b, i)?;
        obj.push((key, v));
        skip_ws(b, i);
        if *i >= b.len() {
            return None;
        }
        match b[*i] {
            b',' => {
                *i += 1;
            }
            b'}' => {
                *i += 1;
                return Some(Json::Obj(obj));
            }
            _ => return None,
        }
    }
}
