#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
notify.py — Envío SMTP con adjuntos múltiples y wrapper de notificación de procesos.

Uso directo (envío simple):
    python src/notify.py -t dest@example.com -s "Asunto" --text "Cuerpo"

Uso como wrapper de otro comando:
    python src/notify.py --run "python src/3_classification/1_train_and_evaluate.py ..." \\
        --subject "Clasificador morfométrico"

Credenciales (variables de entorno o keyring):
    export SMTP_USER="tu.cuenta@gmail.com"
    export SMTP_PASS="app_password_de_16_caracteres"

    O en keyring (una sola vez):
        python3 -c "import keyring; keyring.set_password('fep-pipeline', 'SMTP_PASS', 'TU_APP_PASSWORD')"

Nota: Para Gmail, genera una App Password en:
    https://myaccount.google.com/apppasswords  (requiere 2FA activado)
"""

from __future__ import annotations

import argparse
import mimetypes
import os
import smtplib
import socket
import ssl
import subprocess
import sys
from datetime import datetime
from email.message import EmailMessage
from pathlib import Path

try:
    import keyring
    _KEYRING_AVAILABLE = True
except ImportError:
    _KEYRING_AVAILABLE = False

# ---------------------------------------------------------------------------
# Configuración por defecto
# ---------------------------------------------------------------------------
KEYRING_SERVICE = "fep-pipeline"
DEFAULT_TO      = "josemanuel.saborit@fisabio.es"


def get_credential(env_var: str, keyring_key: str) -> str:
    """Lee credencial de variable de entorno o del keyring del SO."""
    val = os.environ.get(env_var, "")
    if val:
        return val
    if _KEYRING_AVAILABLE:
        val = keyring.get_password(KEYRING_SERVICE, keyring_key) or ""
    return val


def guess_mime(path: Path) -> tuple[str, str]:
    ctype, _ = mimetypes.guess_type(str(path))
    if not ctype:
        return "application", "octet-stream"
    return ctype.split("/", 1)  # type: ignore[return-value]


def send_email(
    subject: str,
    body: str,
    *,
    to: list[str] | None = None,
    attachments: list[Path] | None = None,
    smtp_host: str | None = None,
    smtp_port: int = 587,
    use_ssl: bool = False,
) -> None:
    user     = get_credential("SMTP_USER", "SMTP_USER")
    password = get_credential("SMTP_PASS", "SMTP_PASS")

    if not user or not password:
        print(
            "[notify] AVISO: credenciales no configuradas.\n"
            "  Ejecuta:\n"
            "    export SMTP_USER='tu.cuenta@gmail.com'\n"
            "    export SMTP_PASS='app_password'\n"
            "  O guárdalas en el keyring:\n"
            "    python3 -c \"import keyring; keyring.set_password('fep-pipeline', 'SMTP_PASS', 'TU_APP_PASSWORD')\"",
            file=sys.stderr,
        )
        return

    host = smtp_host or os.getenv("SMTP_HOST", "smtp.gmail.com")
    recipients = to or [DEFAULT_TO]

    msg = EmailMessage()
    msg["From"]    = user
    msg["To"]      = ", ".join(recipients)
    msg["Subject"] = f"[FEP Pipeline] {subject}"
    msg.set_content(body)

    for item in (attachments or []):
        p = Path(item).expanduser()
        if p.exists():
            maintype, subtype = guess_mime(p)
            with open(p, "rb") as fh:
                msg.add_attachment(fh.read(), maintype=maintype, subtype=subtype, filename=p.name)

    def _make_context(verify: bool) -> ssl.SSLContext:
        if verify:
            return ssl.create_default_context()
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
        return ctx

    def _send(context: ssl.SSLContext) -> None:
        if use_ssl:
            with smtplib.SMTP_SSL(host, smtp_port or 465, context=context) as s:
                s.login(user, password)
                s.send_message(msg, to_addrs=recipients)
        else:
            with smtplib.SMTP(host, smtp_port) as s:
                s.ehlo()
                s.starttls(context=context)
                s.login(user, password)
                s.send_message(msg, to_addrs=recipients)

    try:
        _send(_make_context(verify=True))
        print(f"[notify] Email enviado: {subject}")
    except ssl.SSLError:
        # Fallback para clusters sin cadena de certificados CA completa
        try:
            _send(_make_context(verify=False))
            print(f"[notify] Email enviado (SSL sin verificación): {subject}")
        except Exception as e:
            print(f"[notify] Error al enviar email: {e}", file=sys.stderr)
    except Exception as e:
        print(f"[notify] Error al enviar email: {e}", file=sys.stderr)


def run_and_notify(command: str, subject: str) -> int:
    host    = socket.gethostname()
    started = datetime.now()
    print(f"[notify] Ejecutando: {command}")

    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    ret = subprocess.call(command, shell=True, env=env)

    elapsed     = datetime.now() - started
    elapsed_str = str(elapsed).split(".")[0]  # HH:MM:SS
    status      = "COMPLETADO ✓" if ret == 0 else f"ERROR (código {ret}) ✗"
    body = (
        f"Proceso : {command}\n"
        f"Estado  : {status}\n"
        f"Inicio  : {started.strftime('%Y-%m-%d %H:%M:%S')}\n"
        f"Duración: {elapsed_str}\n"
        f"Host    : {host}\n"
    )
    send_email(f"{subject} — {status}", body)
    return ret


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Wrapper de proceso
    p.add_argument("--run", metavar="COMANDO",
                   help="Ejecuta este comando y notifica al terminar.")
    p.add_argument("--subject", default="Proceso completado",
                   help="Asunto del email.")

    # Envío directo
    p.add_argument("-t", "--to", nargs="+", default=[DEFAULT_TO],
                   help="Destinatarios.")
    p.add_argument("--text", default="", help="Cuerpo del email.")
    p.add_argument("--text-file", help="Cargar cuerpo desde fichero.")
    p.add_argument("-a", "--attach", action="append", default=[],
                   help="Adjunto (repite -a para varios).")

    # SMTP
    p.add_argument("--smtp-host", default=None)
    p.add_argument("--smtp-port", type=int, default=587)
    p.add_argument("--ssl", action="store_true", help="SSL directo (puerto 465).")

    args = p.parse_args()

    if args.run:
        sys.exit(run_and_notify(args.run, args.subject))
    else:
        body = args.text
        if not body and args.text_file:
            body = Path(args.text_file).read_text(encoding="utf-8")
        elif not body and not sys.stdin.isatty():
            body = sys.stdin.read()

        send_email(
            args.subject,
            body,
            to=args.to,
            attachments=[Path(a) for a in args.attach],
            smtp_host=args.smtp_host,
            smtp_port=args.smtp_port,
            use_ssl=args.ssl,
        )


if __name__ == "__main__":
    main()
