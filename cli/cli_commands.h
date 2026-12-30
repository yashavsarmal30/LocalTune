// SPDX-License-Identifier: Apache-2.0
// Command handlers for the LocalTune CLI over the public C11 ABI.
#ifndef LOCALTUNE_CLI_COMMANDS_H
#define LOCALTUNE_CLI_COMMANDS_H

#include "cli_args.h"

namespace localtune::cli {

int handle_help(const CliArgs& args);
int handle_version(const CliArgs& args);
int handle_capabilities(const CliArgs& args);
int handle_inspect_data(const CliArgs& args);
int handle_inspect(lt_session* session, const CliArgs& args);
int handle_job_verb(const CliArgs& args);
int dispatch_command(const CliArgs& args);

}  // namespace localtune::cli

#endif  // LOCALTUNE_CLI_COMMANDS_H
