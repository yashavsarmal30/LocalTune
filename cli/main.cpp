// SPDX-License-Identifier: Apache-2.0
// LocalTune CLI shell built exclusively over the public C11 ABI.
#include "cli_args.h"
#include "cli_commands.h"
#include "cli_output.h"

int main(int argc, char** argv) {
    localtune::cli::CliArgs args;
    const localtune::cli::ParseOutcome parsed = localtune::cli::parse_cli_args(argc, argv, args);
    if (!parsed.ok) {
        if (parsed.missing_verb) {
            localtune::cli::print_usage();
        } else {
            localtune::cli::emit_error(args.as_json, parsed.status, parsed.error);
        }
        return 2;
    }
    return localtune::cli::dispatch_command(args);
}
