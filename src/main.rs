// SPDX-License-Identifier: MIT
//! Command-line sampling experiments and statistical summaries.

use std::collections::HashMap;
use std::path::Path;

use stochastic_specter::distributions::softmax;
use stochastic_specter::rng::Rng;
use stochastic_specter::sampling::{Sampler, SamplingConfig, Strategy};
use stochastic_specter::stats::{chi_square_uniform, distinct_n, entropy_of_counts};
use stochastic_specter::Result;

fn main() {
    if let Err(error) = run() {
        eprintln!("error: {error}");
        std::process::exit(1);
    }
}

fn run() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        print_usage();
        return Ok(());
    }
    let options = parse_options(&args[2..]);
    match args[1].as_str() {
        "sample" => sample(&options),
        "compare" => compare(&options),
        "stats" => stats(&options),
        "help" | "--help" | "-h" => {
            print_usage();
            Ok(())
        }
        other => Err(stochastic_specter::Error::input(format!(
            "unknown command {other:?}; run with --help"
        ))),
    }
}

fn sample(options: &HashMap<String, String>) -> Result<()> {
    let config = config_from_options(options)?;
    let samples = usize_option(options, "--samples", 10_000)?;
    let seed = u64_option(options, "--seed", 42)?;
    let mut rng = Rng::seeded(seed);
    let logits = logits_from_options(options, &mut rng)?;
    let probabilities = softmax(&logits)?;
    let mut sampler = Sampler::new(config)?;
    let mut history = Vec::with_capacity(samples);
    let mut counts = vec![0usize; logits.len()];

    for _ in 0..samples {
        let token = sampler.sample(&logits, &history, &mut rng)?;
        counts[token] += 1;
        history.push(token);
        if history.len() > 256 {
            history.remove(0);
        }
    }
    let entropy = entropy_of_counts(&counts)?;
    let (chi_square, dof) = chi_square_uniform(&counts)?;
    let distinct = distinct_n(&history, 1)?;

    println!(
        "command=sample vocab={} samples={samples} strategy={} temperature={:.4}",
        logits.len(),
        strategy_name(&sampler.config().strategy),
        sampler.config().temperature
    );
    println!("base_entropy={:.6}", stochastic_specter::stats::distribution_entropy(&probabilities)?);
    println!("sample_entropy={entropy:.6}");
    println!("distinct_1={distinct:.6}");
    println!("chi_square={chi_square:.6} dof={dof}");
    print_top_tokens(&counts, 8);
    Ok(())
}

fn compare(options: &HashMap<String, String>) -> Result<()> {
    let samples = usize_option(options, "--samples", 2_000)?;
    let seed = u64_option(options, "--seed", 42)?;
    let mut rng = Rng::seeded(seed);
    let logits = logits_from_options(options, &mut rng)?;
    let base = config_from_options(options)?;
    let mut strategies = Vec::new();
    strategies.push(("greedy", SamplingConfig {
        strategy: Strategy::Greedy,
        ..base.clone()
    }));
    strategies.push(("temperature", SamplingConfig {
        strategy: Strategy::Temperature,
        ..base.clone()
    }));
    strategies.push(("top_k", SamplingConfig {
        strategy: Strategy::TopK,
        top_k: 20.min(logits.len()),
        ..base.clone()
    }));
    strategies.push(("top_p", SamplingConfig {
        strategy: Strategy::TopP,
        top_p: 0.9,
        ..base.clone()
    }));
    strategies.push(("min_p", SamplingConfig {
        strategy: Strategy::MinP,
        min_p: 0.05,
        ..base.clone()
    }));
    strategies.push(("typical", SamplingConfig {
        strategy: Strategy::Typical,
        typical_p: 0.9,
        ..base.clone()
    }));
    strategies.push(("eta", SamplingConfig {
        strategy: Strategy::Eta,
        eta: 0.5,
        ..base.clone()
    }));
    strategies.push(("mirostat_v1", SamplingConfig {
        strategy: Strategy::MirostatV1,
        ..base.clone()
    }));
    strategies.push(("mirostat_v2", SamplingConfig {
        strategy: Strategy::MirostatV2,
        ..base.clone()
    }));

    println!("strategy,entropy,distinct_1,chi_square,top_token");
    for (name, config) in strategies {
        let mut rng = Rng::seeded(seed);
        let mut sampler = Sampler::new(config)?;
        let mut history = Vec::with_capacity(samples);
        let mut counts = vec![0usize; logits.len()];
        for _ in 0..samples {
            let token = sampler.sample(&logits, &history, &mut rng)?;
            counts[token] += 1;
            history.push(token);
            if history.len() > 128 {
                history.remove(0);
            }
        }
        let entropy = entropy_of_counts(&counts)?;
        let (chi_square, _) = chi_square_uniform(&counts)?;
        let distinct = distinct_n(&history, 1)?;
        let top = counts
            .iter()
            .enumerate()
            .max_by_key(|(index, count)| (**count, std::cmp::Reverse(*index)))
            .map_or(0, |(index, _)| *index);
        println!("{name},{entropy:.6},{distinct:.6},{chi_square:.6},{top}");
    }
    Ok(())
}

fn stats(options: &HashMap<String, String>) -> Result<()> {
    let raw = options
        .get("--counts")
        .ok_or_else(|| stochastic_specter::Error::input("--counts is required"))?;
    let counts = parse_counts(raw)?;
    let entropy = entropy_of_counts(&counts)?;
    let (chi_square, dof) = chi_square_uniform(&counts)?;
    let total: usize = counts.iter().sum();
    println!("categories={} total={total}", counts.len());
    println!("entropy={entropy:.6}");
    println!("chi_square={chi_square:.6} dof={dof}");
    Ok(())
}

fn config_from_options(options: &HashMap<String, String>) -> Result<SamplingConfig> {
    let strategy = match options.get("--strategy").map(String::as_str) {
        None => Strategy::TopP,
        Some("greedy") => Strategy::Greedy,
        Some("temperature") => Strategy::Temperature,
        Some("top-k") | Some("top_k") => Strategy::TopK,
        Some("top-p") | Some("top_p") => Strategy::TopP,
        Some("min-p") | Some("min_p") => Strategy::MinP,
        Some("typical") => Strategy::Typical,
        Some("eta") => Strategy::Eta,
        Some("mirostat-v1") | Some("mirostat_v1") => Strategy::MirostatV1,
        Some("mirostat-v2") | Some("mirostat_v2") => Strategy::MirostatV2,
        Some(other) => {
            return Err(stochastic_specter::Error::input(format!(
                "unknown strategy {other:?}"
            )))
        }
    };
    Ok(SamplingConfig {
        strategy,
        temperature: f64_option(options, "--temperature", 1.0)?,
        top_k: usize_option(options, "--top-k", 0)?,
        top_p: f64_option(options, "--top-p", 0.9)?,
        min_p: f64_option(options, "--min-p", 0.0)?,
        typical_p: f64_option(options, "--typical-p", 0.9)?,
        eta: f64_option(options, "--eta", 0.5)?,
        mirostat_tau: f64_option(options, "--tau", 5.0)?,
        mirostat_eta: f64_option(options, "--mirostat-eta", 0.1)?,
        repetition_penalty: f64_option(options, "--repetition", 1.0)?,
        frequency_penalty: f64_option(options, "--frequency", 0.0)?,
        presence_penalty: f64_option(options, "--presence", 0.0)?,
        no_repeat_ngram: usize_option(options, "--no-repeat", 0)?,
    })
}

fn logits_from_options(options: &HashMap<String, String>, rng: &mut Rng) -> Result<Vec<f64>> {
    if let Some(path) = options.get("--logits") {
        let text = std::fs::read_to_string(Path::new(path.as_str()))
            .map_err(|error| stochastic_specter::Error::Io(error.to_string()))?;
        let logits = text
            .split_whitespace()
            .map(|token| {
                token
                    .parse::<f64>()
                    .map_err(|_| stochastic_specter::Error::parse("logit is not numeric"))
            })
            .collect::<Result<Vec<f64>>>()?;
        if logits.is_empty() {
            return Err(stochastic_specter::Error::input("logits file is empty"));
        }
        if logits.len() < 2 {
            return Err(stochastic_specter::Error::input("at least two logits are required"));
        }
        return Ok(logits);
    }
    let vocab = usize_option(options, "--vocab", 64)?;
    if vocab < 2 {
        return Err(stochastic_specter::Error::input("--vocab must be at least 2"));
    }
    let mut logits = Vec::with_capacity(vocab);
    for index in 0..vocab {
        let rank_bias = 2.5 * (vocab - index) as f64 / vocab as f64;
        logits.push(rng.normal() + rank_bias);
    }
    Ok(logits)
}

fn print_top_tokens(counts: &[usize], limit: usize) {
    let mut indices: Vec<usize> = (0..counts.len()).collect();
    indices.sort_by(|&left, &right| counts[right].cmp(&counts[left]).then(left.cmp(&right)));
    print!("top_tokens=");
    for (position, index) in indices.iter().take(limit).enumerate() {
        if position > 0 {
            print!(",");
        }
        print!("{index}:{}", counts[*index]);
    }
    println!();
}

fn parse_counts(raw: &str) -> Result<Vec<usize>> {
    let counts = raw
        .split(|character: char| character == ',' || character.is_whitespace())
        .filter(|token| !token.is_empty())
        .map(|token| {
            token
                .parse::<usize>()
                .map_err(|_| stochastic_specter::Error::input("counts must be unsigned integers"))
        })
        .collect::<Result<Vec<usize>>>()?;
    if counts.len() < 2 {
        return Err(stochastic_specter::Error::input("provide at least two counts"));
    }
    Ok(counts)
}

fn strategy_name(strategy: &Strategy) -> &'static str {
    match strategy {
        Strategy::Greedy => "greedy",
        Strategy::Temperature => "temperature",
        Strategy::TopK => "top-k",
        Strategy::TopP => "top-p",
        Strategy::MinP => "min-p",
        Strategy::Typical => "typical",
        Strategy::Eta => "eta",
        Strategy::MirostatV1 => "mirostat-v1",
        Strategy::MirostatV2 => "mirostat-v2",
    }
}

fn parse_options(args: &[String]) -> HashMap<String, String> {
    let mut options = HashMap::new();
    let mut index = 0;
    while index < args.len() {
        if args[index].starts_with("--") && index + 1 < args.len() {
            options.insert(args[index].clone(), args[index + 1].clone());
            index += 2;
        } else {
            index += 1;
        }
    }
    options
}

fn usize_option(options: &HashMap<String, String>, name: &str, default: usize) -> Result<usize> {
    match options.get(name) {
        Some(value) => value
            .parse()
            .map_err(|_| stochastic_specter::Error::input(format!("{name} must be an integer"))),
        None => Ok(default),
    }
}

fn u64_option(options: &HashMap<String, String>, name: &str, default: u64) -> Result<u64> {
    match options.get(name) {
        Some(value) => value
            .parse()
            .map_err(|_| stochastic_specter::Error::input(format!("{name} must be an integer"))),
        None => Ok(default),
    }
}

fn f64_option(options: &HashMap<String, String>, name: &str, default: f64) -> Result<f64> {
    match options.get(name) {
        Some(value) => value
            .parse()
            .map_err(|_| stochastic_specter::Error::input(format!("{name} must be numeric"))),
        None => Ok(default),
    }
}

fn print_usage() {
    println!(
        "\
stochastic-specter — decoding strategies and distribution checks

USAGE:
  stochastic-specter <command> [options]

COMMANDS:
  sample    Draw tokens and print distribution summaries
  compare   Compare strategies on the same logits
  stats     Compute entropy and chi-square from counts
  help      Show this message

OPTIONS:
  --logits PATH       Whitespace-separated logits (default: synthetic)
  --vocab N           Synthetic vocabulary size (default: 64)
  --strategy NAME     greedy, temperature, top-k, top-p, min-p, typical,
                      eta, mirostat-v1, mirostat-v2
  --temperature F     Sampling temperature (default: 1.0)
  --top-k N           Top-k cutoff (default: 0, disabled)
  --top-p F           Nucleus mass (default: 0.9)
  --min-p F           Relative minimum probability (default: 0.0)
  --typical-p F       Typical-sampling mass (default: 0.9)
  --eta F             Eta probability cap (default: 0.5)
  --tau F             Mirostat target surprise (default: 5.0)
  --mirostat-eta F    Mirostat learning rate (default: 0.1)
  --repetition F      Repetition penalty (default: 1.0)
  --frequency F       Frequency penalty (default: 0.0)
  --presence F        Presence penalty (default: 0.0)
  --no-repeat N       Block repeated n-grams (default: 0)
  --samples N         Number of samples (default: 10000)
  --seed N            Deterministic seed
  --counts LIST       Counts for the stats command

Synthetic logits are generated locally; no model is downloaded."
    );
}
