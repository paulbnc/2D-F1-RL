def _log(message: str, log_file: str, verbose: bool) -> None:
    """Ajoute message à log_file, et l'affiche dans la console si verbose."""

    with open(log_file, "a", encoding="utf-8") as f:
        f.write(message + "\n")

    if verbose:
        print(message, flush=True)
