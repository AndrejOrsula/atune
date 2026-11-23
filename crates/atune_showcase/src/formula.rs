//! The formula language of the demo's custom landscape.
//!
//! A formula is an expression in `x` and `y`: decimal numbers, the constants
//! `pi` and `e`, `+ - * / ^` (`**` is an alias of `^`), parentheses, implicit
//! multiplication (`2x`, `3(x + 1)`, `x y`), and the functions in [`FUNCTIONS`].
//! The typographic forms the page prints (`−`, `×`, `·`, `÷`, `π`, `²`, `³`)
//! are accepted too. `^` binds tighter than a leading minus, so `-x^2` is
//! `-(x^2)`, and it is right-associative.
//!
//! [`Formula::parse`] compiles the source to a postfix program whose stack
//! depth is known statically, so [`Formula::evaluate`] runs without allocating
//! or recursing. Source length, nesting depth, and stack depth are capped, so a
//! hostile query string cannot exhaust the page.

use core::f64::consts;
use core::fmt;
use core::fmt::{Display, Formatter};
use core::str::FromStr;
use std::error;

/// The longest accepted source, in bytes.
pub const MAX_LEN: usize = 4096;

/// The deepest accepted nesting of parentheses, function calls, and signs.
pub const MAX_NESTING: usize = 32;

/// The largest stack a compiled formula may need.
const MAX_STACK: usize = 64;

/// The functions a formula may call, with their argument counts.
pub const FUNCTIONS: [(&str, usize); 23] = [
    ("sin", 1),
    ("cos", 1),
    ("tan", 1),
    ("asin", 1),
    ("acos", 1),
    ("atan", 1),
    ("sinh", 1),
    ("cosh", 1),
    ("tanh", 1),
    ("exp", 1),
    ("log", 1),
    ("ln", 1),
    ("log10", 1),
    ("log2", 1),
    ("sqrt", 1),
    ("abs", 1),
    ("floor", 1),
    ("ceil", 1),
    ("sign", 1),
    ("min", 2),
    ("max", 2),
    ("atan2", 2),
    ("hypot", 2),
];

/// Why a source is not a formula.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseError {
    /// The 1-based character column the problem was found at.
    pub column: usize,
    /// What is wrong, as the page shows it.
    pub message: String,
}

impl Display for ParseError {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "column {}: {}", self.column, self.message)
    }
}

impl error::Error for ParseError {}

/// One instruction of a compiled formula.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Op {
    Const(f64),
    X,
    Y,
    Neg,
    Add,
    Sub,
    Mul,
    Div,
    /// `^` with a small integer constant exponent, computed by repeated
    /// multiplication so it rounds the same on every platform.
    PowInt(i32),
    Pow,
    Unary(Unary),
    Binary(Binary),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Unary {
    Sin,
    Cos,
    Tan,
    Asin,
    Acos,
    Atan,
    Sinh,
    Cosh,
    Tanh,
    Exp,
    Ln,
    Log10,
    Log2,
    Sqrt,
    Abs,
    Floor,
    Ceil,
    Sign,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Binary {
    Min,
    Max,
    Atan2,
    Hypot,
}

impl Unary {
    fn apply(self, v: f64) -> f64 {
        match self {
            Self::Sin => v.sin(),
            Self::Cos => v.cos(),
            Self::Tan => v.tan(),
            Self::Asin => v.asin(),
            Self::Acos => v.acos(),
            Self::Atan => v.atan(),
            Self::Sinh => v.sinh(),
            Self::Cosh => v.cosh(),
            Self::Tanh => v.tanh(),
            Self::Exp => v.exp(),
            Self::Ln => v.ln(),
            Self::Log10 => v.log10(),
            Self::Log2 => v.log2(),
            Self::Sqrt => v.sqrt(),
            Self::Abs => v.abs(),
            Self::Floor => v.floor(),
            Self::Ceil => v.ceil(),
            Self::Sign => sign(v),
        }
    }
}

fn sign(v: f64) -> f64 {
    if v > 0.0 {
        1.0
    } else if v < 0.0 {
        -1.0
    } else {
        // `signum` maps 0 to 1; the mathematical sign of 0 is 0. NaN and
        // a signed zero pass through.
        v
    }
}

impl Binary {
    fn apply(self, a: f64, b: f64) -> f64 {
        match self {
            Self::Min => a.min(b),
            Self::Max => a.max(b),
            Self::Atan2 => a.atan2(b),
            Self::Hypot => a.hypot(b),
        }
    }
}

/// A built-in function: one argument or two.
#[derive(Debug, Clone, Copy)]
enum Function {
    Unary(Unary),
    Binary(Binary),
}

/// The function named `name`, if the language has one.
fn function(name: &str) -> Option<Function> {
    Some(match name {
        "sin" => Function::Unary(Unary::Sin),
        "cos" => Function::Unary(Unary::Cos),
        "tan" => Function::Unary(Unary::Tan),
        "asin" => Function::Unary(Unary::Asin),
        "acos" => Function::Unary(Unary::Acos),
        "atan" => Function::Unary(Unary::Atan),
        "sinh" => Function::Unary(Unary::Sinh),
        "cosh" => Function::Unary(Unary::Cosh),
        "tanh" => Function::Unary(Unary::Tanh),
        "exp" => Function::Unary(Unary::Exp),
        "log" | "ln" => Function::Unary(Unary::Ln),
        "log10" => Function::Unary(Unary::Log10),
        "log2" => Function::Unary(Unary::Log2),
        "sqrt" => Function::Unary(Unary::Sqrt),
        "abs" => Function::Unary(Unary::Abs),
        "floor" => Function::Unary(Unary::Floor),
        "ceil" => Function::Unary(Unary::Ceil),
        "sign" => Function::Unary(Unary::Sign),
        "min" => Function::Binary(Binary::Min),
        "max" => Function::Binary(Binary::Max),
        "atan2" => Function::Binary(Binary::Atan2),
        "hypot" => Function::Binary(Binary::Hypot),
        _ => return None,
    })
}

/// `base` to the small integer power `n`, by binary exponentiation. Only
/// multiplications and one division, so every platform rounds alike.
fn pow_int(base: f64, n: i32) -> f64 {
    let mut result = 1.0;
    let mut factor = base;
    let mut exponent = n.unsigned_abs();
    while exponent > 0 {
        if exponent & 1 == 1 {
            result *= factor;
        }
        factor *= factor;
        exponent >>= 1;
    }
    if n < 0 { 1.0 / result } else { result }
}

#[derive(Debug, Clone, PartialEq)]
enum Token {
    Number(f64),
    Name(String),
    Plus,
    Minus,
    Star,
    Slash,
    Caret,
    Open,
    Close,
    Comma,
    End,
}

impl Token {
    fn describe(&self) -> String {
        match self {
            Self::Number(value) => format!("the number {value}"),
            Self::Name(name) => format!("'{name}'"),
            Self::Plus => "'+'".to_owned(),
            Self::Minus => "'-'".to_owned(),
            Self::Star => "'*'".to_owned(),
            Self::Slash => "'/'".to_owned(),
            Self::Caret => "'^'".to_owned(),
            Self::Open => "'('".to_owned(),
            Self::Close => "')'".to_owned(),
            Self::Comma => "','".to_owned(),
            Self::End => "the end of the formula".to_owned(),
        }
    }

    /// Whether the token can begin an operand, so that it multiplies the
    /// operand before it (`2x`, `x(y + 1)`).
    const fn starts_operand(&self) -> bool {
        matches!(self, Self::Number(_) | Self::Name(_) | Self::Open)
    }
}

fn number_token(chars: &[char], start: usize, column: usize) -> Result<(Token, usize), ParseError> {
    let mut end = start;
    while chars
        .get(end)
        .is_some_and(|c| c.is_ascii_digit() || *c == '.')
    {
        end += 1;
    }
    // An exponent only when digits follow, so `2e` is `2 * e`.
    if matches!(chars.get(end), Some('e' | 'E')) {
        let signed = usize::from(matches!(chars.get(end + 1), Some('+' | '-')));
        if chars
            .get(end + 1 + signed)
            .is_some_and(char::is_ascii_digit)
        {
            end += 1 + signed;
            while chars.get(end).is_some_and(char::is_ascii_digit) {
                end += 1;
            }
        }
    }
    let text: String = chars.get(start..end).unwrap_or_default().iter().collect();
    let value = text.parse::<f64>().map_err(|_| ParseError {
        column,
        message: format!("'{text}' is not a number"),
    })?;
    Ok((Token::Number(value), end))
}

fn name_token(chars: &[char], start: usize) -> (Token, usize) {
    let mut end = start;
    while chars
        .get(end)
        .is_some_and(|c| c.is_ascii_alphanumeric() || *c == '_')
    {
        end += 1;
    }
    let name: String = chars.get(start..end).unwrap_or_default().iter().collect();
    (Token::Name(name.to_ascii_lowercase()), end)
}

/// The operator or punctuation token `c` starts, with how many characters it
/// spans: `**` is the two-character spelling of `^`.
fn symbol_token(c: char, next: Option<&char>) -> Option<(Token, usize)> {
    let token = match c {
        '+' => Token::Plus,
        '-' | '−' => Token::Minus,
        '*' if next == Some(&'*') => return Some((Token::Caret, 2)),
        '*' | '×' | '·' | '⋅' => Token::Star,
        '/' | '÷' => Token::Slash,
        '^' => Token::Caret,
        '(' => Token::Open,
        ')' => Token::Close,
        ',' => Token::Comma,
        'π' => Token::Name("pi".to_owned()),
        _ => return None,
    };
    Some((token, 1))
}

/// The power a superscript digit raises to.
const fn superscript_power(c: char) -> Option<f64> {
    match c {
        '²' => Some(2.0),
        '³' => Some(3.0),
        _ => None,
    }
}

/// Splits `source` into tokens, each with its 1-based column.
fn tokenize(source: &str) -> Result<Vec<(Token, usize)>, ParseError> {
    let chars: Vec<char> = source.chars().collect();
    let mut tokens = Vec::new();
    let mut i = 0;
    while let Some(&c) = chars.get(i) {
        let column = i + 1;
        if let Some((token, width)) = symbol_token(c, chars.get(i + 1)) {
            tokens.push((token, column));
            i += width;
            continue;
        }
        if let Some(power) = superscript_power(c) {
            tokens.push((Token::Caret, column));
            tokens.push((Token::Number(power), column));
            i += 1;
            continue;
        }
        if c.is_whitespace() {
            i += 1;
            continue;
        }
        if c.is_ascii_digit() || c == '.' {
            let (token, end) = number_token(&chars, i, column)?;
            tokens.push((token, column));
            i = end;
            continue;
        }
        if c.is_ascii_alphabetic() {
            let (token, end) = name_token(&chars, i);
            tokens.push((token, column));
            i = end;
            continue;
        }
        return Err(ParseError {
            column,
            message: format!("unexpected character '{c}'"),
        });
    }
    tokens.push((Token::End, chars.len() + 1));
    Ok(tokens)
}

/// A recursive-descent parser that emits postfix code as it goes.
struct Parser {
    tokens: Vec<(Token, usize)>,
    position: usize,
    ops: Vec<Op>,
    depth: usize,
    stack: usize,
    max_stack: usize,
}

impl Parser {
    fn peek(&self) -> &Token {
        self.tokens
            .get(self.position)
            .map_or(&Token::End, |(t, _)| t)
    }

    fn column(&self) -> usize {
        self.tokens.get(self.position).map_or(0, |(_, c)| *c)
    }

    fn next(&mut self) -> Token {
        let token = self.peek().clone();
        self.position += 1;
        token
    }

    fn error<T>(&self, message: String) -> Result<T, ParseError> {
        Err(ParseError {
            column: self.column(),
            message,
        })
    }

    /// Emits `op`, tracking the stack depth it leaves.
    fn emit(&mut self, op: Op) -> Result<(), ParseError> {
        let (pops, pushes) = match op {
            Op::Const(_) | Op::X | Op::Y => (0, 1),
            Op::Neg | Op::PowInt(_) | Op::Unary(_) => (1, 1),
            Op::Add | Op::Sub | Op::Mul | Op::Div | Op::Pow | Op::Binary(_) => (2, 1),
        };
        self.stack = self.stack + pushes - pops;
        self.max_stack = self.max_stack.max(self.stack);
        if self.max_stack > MAX_STACK {
            return self.error("the formula is too complex".to_owned());
        }
        self.ops.push(op);
        Ok(())
    }

    fn nest(&mut self) -> Result<(), ParseError> {
        self.depth += 1;
        if self.depth > MAX_NESTING {
            return self.error(format!("nesting is limited to {MAX_NESTING} levels"));
        }
        Ok(())
    }

    fn expression(&mut self) -> Result<(), ParseError> {
        self.nest()?;
        self.term()?;
        loop {
            let op = match self.peek() {
                Token::Plus => Op::Add,
                Token::Minus => Op::Sub,
                _ => break,
            };
            self.next();
            self.term()?;
            self.emit(op)?;
        }
        self.depth -= 1;
        Ok(())
    }

    fn term(&mut self) -> Result<(), ParseError> {
        self.signed()?;
        loop {
            let op = match self.peek() {
                Token::Star => {
                    self.next();
                    Op::Mul
                }
                Token::Slash => {
                    self.next();
                    Op::Div
                }
                token if token.starts_operand() => Op::Mul,
                _ => break,
            };
            self.signed()?;
            self.emit(op)?;
        }
        Ok(())
    }

    fn signed(&mut self) -> Result<(), ParseError> {
        match self.peek() {
            Token::Minus => {
                self.next();
                self.nest()?;
                self.signed()?;
                self.depth -= 1;
                self.emit(Op::Neg)
            }
            Token::Plus => {
                self.next();
                self.nest()?;
                self.signed()?;
                self.depth -= 1;
                Ok(())
            }
            _ => self.power(),
        }
    }

    fn power(&mut self) -> Result<(), ParseError> {
        self.operand()?;
        if self.peek() != &Token::Caret {
            return Ok(());
        }
        self.next();
        // A small integer constant exponent (optionally negated) multiplies.
        let constant = match (
            self.tokens.get(self.position).map(|(t, _)| t),
            self.tokens.get(self.position + 1).map(|(t, _)| t),
            self.tokens.get(self.position + 2).map(|(t, _)| t),
        ) {
            (Some(Token::Number(n)), Some(next), _) if !binds_to_exponent(next) => {
                small_integer(*n).map(|n| (n, 1))
            }
            (Some(Token::Minus), Some(Token::Number(n)), Some(next))
                if !binds_to_exponent(next) =>
            {
                small_integer(*n).map(|n| (-n, 2))
            }
            _ => None,
        };
        if let Some((n, tokens)) = constant {
            self.position += tokens;
            return self.emit(Op::PowInt(n));
        }
        self.nest()?;
        self.signed()?;
        self.depth -= 1;
        self.emit(Op::Pow)
    }

    fn operand(&mut self) -> Result<(), ParseError> {
        let column = self.column();
        match self.next() {
            Token::Number(value) => self.emit(Op::Const(value)),
            Token::Open => {
                self.expression()?;
                self.expect_close("to close this '('")
            }
            Token::Name(name) => self.name(&name, column),
            token => {
                self.position -= 1;
                self.error(format!(
                    "expected a number, x, y or '(', found {}",
                    token.describe()
                ))
            }
        }
    }

    fn name(&mut self, name: &str, column: usize) -> Result<(), ParseError> {
        match name {
            "x" => self.emit(Op::X),
            "y" => self.emit(Op::Y),
            "pi" => self.emit(Op::Const(consts::PI)),
            "e" => self.emit(Op::Const(consts::E)),
            _ => self.function_call(name, column),
        }
    }

    fn function_call(&mut self, name: &str, column: usize) -> Result<(), ParseError> {
        let Some(function) = function(name) else {
            return Err(ParseError {
                column,
                message: format!("unknown name '{name}'; the variables are x and y"),
            });
        };
        if self.peek() != &Token::Open {
            return self.error(format!("{name} needs parentheses, as in {name}(x)"));
        }
        self.next();
        self.nest()?;
        self.expression()?;
        match function {
            Function::Unary(unary) => self.unary_call(name, unary)?,
            Function::Binary(binary) => self.binary_call(name, binary)?,
        }
        self.depth -= 1;
        Ok(())
    }

    fn unary_call(&mut self, name: &str, unary: Unary) -> Result<(), ParseError> {
        self.expect_close(&format!("after the argument of {name}"))?;
        self.emit(Op::Unary(unary))
    }

    fn binary_call(&mut self, name: &str, binary: Binary) -> Result<(), ParseError> {
        if self.peek() != &Token::Comma {
            return self.error(format!("{name} takes two arguments, as in {name}(x, y)"));
        }
        self.next();
        self.expression()?;
        self.expect_close(&format!("after the arguments of {name}"))?;
        self.emit(Op::Binary(binary))
    }

    fn expect_close(&mut self, context: &str) -> Result<(), ParseError> {
        if self.peek() == &Token::Close {
            self.next();
            return Ok(());
        }
        let found = self.peek().describe();
        self.error(format!("expected ')' {context}, found {found}"))
    }
}

/// Whether `token`, right after an exponent's number, extends that exponent
/// (`2^3^2` is `2^9`), so the number alone is not the whole exponent.
const fn binds_to_exponent(token: &Token) -> bool {
    matches!(token, Token::Caret)
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "the value is checked to be a whole number within ±16 first"
)]
fn small_integer(value: f64) -> Option<i32> {
    (value.fract() == 0.0 && value.abs() <= 16.0).then_some(value as i32)
}

/// A compiled formula in `x` and `y`.
#[derive(Debug, Clone, PartialEq)]
pub struct Formula {
    source: String,
    ops: Vec<Op>,
}

impl Formula {
    /// Compiles `source`.
    ///
    /// # Errors
    ///
    /// The source is empty, too long, too deeply nested, or not a formula.
    pub fn parse(source: &str) -> Result<Self, ParseError> {
        if source.len() > MAX_LEN {
            return Err(ParseError {
                column: MAX_LEN,
                message: format!("the formula is longer than {MAX_LEN} characters"),
            });
        }
        let mut parser = Parser {
            tokens: tokenize(source)?,
            position: 0,
            ops: Vec::new(),
            depth: 0,
            stack: 0,
            max_stack: 0,
        };
        if parser.peek() == &Token::End {
            return parser.error("the formula is empty".to_owned());
        }
        parser.expression()?;
        if parser.peek() != &Token::End {
            let found = parser.peek().describe();
            return parser.error(format!("expected an operator, found {found}"));
        }
        Ok(Self {
            source: source.trim().to_owned(),
            ops: parser.ops,
        })
    }

    /// The source text, trimmed.
    #[must_use]
    pub fn source(&self) -> &str {
        &self.source
    }

    /// Evaluates the formula at `(x, y)`. Domain errors give NaN or an
    /// infinity, as the underlying float operations do.
    #[must_use]
    pub fn evaluate(&self, x: f64, y: f64) -> f64 {
        let mut stack = [0.0_f64; MAX_STACK];
        let mut top = 0_usize;
        for op in &self.ops {
            let value = evaluate_op(*op, x, y, &stack, &mut top);
            if let Some(slot) = stack.get_mut(top) {
                *slot = value;
            }
            top += 1;
        }
        stack.first().copied().unwrap_or(f64::NAN)
    }
}

// Parsing proved the depth stays within 1..=MAX_STACK, so every
// access is in bounds; `get` keeps a would-be bug a NaN, not a panic.
fn pop(stack: &[f64; MAX_STACK], top: &mut usize) -> f64 {
    *top = top.saturating_sub(1);
    stack.get(*top).copied().unwrap_or(f64::NAN)
}

fn evaluate_op(op: Op, x: f64, y: f64, stack: &[f64; MAX_STACK], top: &mut usize) -> f64 {
    match op {
        Op::Const(value) => value,
        Op::X => x,
        Op::Y => y,
        Op::Neg => -pop(stack, top),
        Op::PowInt(n) => pow_int(pop(stack, top), n),
        Op::Unary(function) => function.apply(pop(stack, top)),
        Op::Add | Op::Sub | Op::Mul | Op::Div | Op::Pow | Op::Binary(_) => {
            let b = pop(stack, top);
            let a = pop(stack, top);
            evaluate_binary(op, a, b)
        }
    }
}

fn evaluate_binary(op: Op, a: f64, b: f64) -> f64 {
    match op {
        Op::Add => a + b,
        Op::Sub => a - b,
        Op::Mul => a * b,
        Op::Div => a / b,
        Op::Pow => a.powf(b),
        Op::Binary(function) => function.apply(a, b),
        _ => f64::NAN,
    }
}

impl FromStr for Formula {
    type Err = ParseError;

    fn from_str(source: &str) -> Result<Self, Self::Err> {
        Self::parse(source)
    }
}

#[cfg(test)]
mod tests {
    use core::f64::consts::{E, PI};

    use super::{FUNCTIONS, Formula, MAX_LEN, MAX_NESTING};

    fn eval(source: &str, x: f64, y: f64) -> f64 {
        Formula::parse(source)
            .unwrap_or_else(|error| panic!("{source}: {error}"))
            .evaluate(x, y)
    }

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() <= 1e-12 * a.abs().max(b.abs()).max(1.0)
    }

    #[test]
    fn from_str_matches_parse() {
        let parsed: Formula = "x * y + 1".parse().expect("a valid formula");
        assert_eq!(
            parsed.evaluate(2.0, 3.0).to_bits(),
            eval("x * y + 1", 2.0, 3.0).to_bits()
        );
        assert_eq!(
            "x +".parse::<Formula>().expect_err("an incomplete formula"),
            Formula::parse("x +").expect_err("an incomplete formula"),
        );
    }

    #[test]
    fn precedence_and_associativity() {
        for (source, expected) in [
            ("1 + 2 * 3", 7.0),
            ("(1 + 2) * 3", 9.0),
            ("2 ^ 3 ^ 2", 512.0),
            ("-2 ^ 2", -4.0),
            ("2 ^ -1", 0.5),
            ("2 ** 3", 8.0),
            ("8 / 4 / 2", 1.0),
            ("10 - 4 - 3", 3.0),
            ("2x", 6.0),
            ("2x^2", 18.0),
            ("3(x + 1)", 12.0),
            ("x y", 6.0),
            ("2pi", 2.0 * PI),
            ("2e", 2.0 * E),
            ("2e1", 20.0),
            ("1.5e-1 x", 0.45),
            ("−x² + 2·y", -5.0),
            ("x³ ÷ 9", 3.0),
            ("2^3x", 24.0),
            ("2^3^x", 2f64.powf(27.0)),
            ("+-+x", -3.0),
            ("x^0.5", 3f64.sqrt()),
        ] {
            let got = eval(source, 3.0, 2.0);
            assert!(close(got, expected), "{source}: {got} != {expected}");
        }
    }

    #[test]
    fn typographic_symbols_match_their_ascii_spellings() {
        for (source, expected) in [("2×x", 6.0), ("2⋅x", 6.0), ("2/x", 2.0 / 3.0), ("π", PI)] {
            let got = eval(source, 3.0, 2.0);
            assert!(close(got, expected), "{source}: {got} != {expected}");
        }
    }

    #[test]
    fn every_function_evaluates() {
        let (first, second) = (0.3_f64, -0.7_f64);
        for (name, arity) in FUNCTIONS {
            assert!(super::function(name).is_some(), "{name}");
            let source = if arity == 1 {
                format!("{name}(x)")
            } else {
                format!("{name}(x, y)")
            };
            let got = eval(&source, first, second);
            let expected = match name {
                "sin" => first.sin(),
                "cos" => first.cos(),
                "tan" => first.tan(),
                "asin" => first.asin(),
                "acos" => first.acos(),
                "atan" => first.atan(),
                "sinh" => first.sinh(),
                "cosh" => first.cosh(),
                "tanh" => first.tanh(),
                "exp" => first.exp(),
                "log" | "ln" => first.ln(),
                "log10" => first.log10(),
                "log2" => first.log2(),
                "sqrt" => first.sqrt(),
                "abs" => first.abs(),
                "floor" => first.floor(),
                "ceil" => first.ceil(),
                "sign" => 1.0,
                "min" => second,
                "max" => first,
                "atan2" => first.atan2(second),
                "hypot" => first.hypot(second),
                _ => panic!("{name} has no expected value"),
            };
            assert_eq!(got.to_bits(), expected.to_bits(), "{name}");
        }
        assert_eq!(eval("sign(x)", 0.0, 0.0).to_bits(), 0.0_f64.to_bits());
        assert_eq!(eval("sign(x)", -2.0, 0.0).to_bits(), (-1.0_f64).to_bits());
        assert_eq!(eval("SIN(PI)", 0.0, 0.0).to_bits(), PI.sin().to_bits());
    }

    #[test]
    fn integer_powers_multiply() {
        for base in [-3.7, -1.0, 0.0, 0.5, 2.0, 1e10] {
            for n in -16_i32..=16 {
                let mut expected = 1.0;
                for _ in 0..n.unsigned_abs() {
                    expected *= base;
                }
                if n < 0 {
                    expected = 1.0 / expected;
                }
                let got = super::pow_int(base, n);
                assert!(
                    got.to_bits() == expected.to_bits() || close(got, expected),
                    "{base}^{n}: {got} != {expected}"
                );
            }
        }
        // A constant integer exponent compiles to the multiplying form.
        assert_eq!(eval("x^2", 1.1, 0.0).to_bits(), (1.1_f64 * 1.1).to_bits());
    }

    #[test]
    fn errors_name_the_column_and_the_problem() {
        for (source, column, fragment) in [
            ("", 1, "empty"),
            ("   ", 4, "empty"),
            ("x +", 4, "found the end"),
            ("(x + 1", 7, "expected ')'"),
            ("x + 1)", 6, "expected an operator"),
            ("z", 1, "unknown name 'z'"),
            ("sin x", 5, "needs parentheses"),
            ("min(x)", 6, "two arguments"),
            ("sin(x, y)", 6, "expected ')'"),
            ("x $ y", 3, "unexpected character '$'"),
            ("1.2.3", 1, "not a number"),
            ("x ^", 4, "found the end"),
            ("*x", 1, "found '*'"),
        ] {
            let error = Formula::parse(source).expect_err(source);
            assert_eq!(error.column, column, "{source}: {error}");
            assert!(error.message.contains(fragment), "{source}: {error}");
        }
    }

    #[test]
    fn limits_bound_length_nesting_and_stack() {
        let long = "x+".repeat(MAX_LEN / 2) + "x";
        assert!(
            Formula::parse(&long)
                .unwrap_err()
                .message
                .contains("longer")
        );
        let nested = format!(
            "{}x{}",
            "(".repeat(MAX_NESTING + 1),
            ")".repeat(MAX_NESTING + 1)
        );
        assert!(
            Formula::parse(&nested)
                .unwrap_err()
                .message
                .contains("nesting")
        );
        let signs = format!("{}x", "-".repeat(MAX_NESTING + 2));
        Formula::parse(&signs).expect_err("excessive unary nesting must fail");
        // Pending operands at every level stay within the stack.
        let deep = format!(
            "{}x{}",
            "x+x*(".repeat(MAX_NESTING - 1),
            ")".repeat(MAX_NESTING - 1)
        );
        // 1 + 1·(1 + 1·(… x)) with 31 levels is 32 at x = 1.
        assert!(close(eval(&deep, 1.0, 0.0), 32.0));
        let ok = format!(
            "{}x{}",
            "(".repeat(MAX_NESTING - 1),
            ")".repeat(MAX_NESTING - 1)
        );
        assert!(close(eval(&ok, 4.0, 0.0), 4.0));
        // A long flat sum keeps a shallow stack.
        let flat = vec!["x"; 500].join(" + ");
        assert!(close(eval(&flat, 1.0, 0.0), 500.0));
    }

    #[test]
    fn domain_errors_are_not_finite() {
        assert!(eval("log(x)", -1.0, 0.0).is_nan());
        assert!(eval("1 / x", 0.0, 0.0).is_infinite());
        assert!(eval("sqrt(x)", -1.0, 0.0).is_nan());
    }

    #[test]
    fn source_is_kept_trimmed() {
        let formula = Formula::parse("  x + y \n").unwrap();
        assert_eq!(formula.source(), "x + y");
        assert_eq!(formula, Formula::parse("x + y").unwrap());
    }
}
