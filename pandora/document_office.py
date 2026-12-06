"""Trusted LibreOffice conversion inside the caller's networkless sandbox.

The marker is an integration guard, not a sandbox: the caller MUST put this
module in its dedicated bwrap runner with no network and narrow file mounts.
LibreOffice and its UNO client inherit the runner's process group, so caller
cancellation kills the complete job. No shell, TCP listener, or persistent
Office instance is used.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import uuid


class OfficeConversionError(RuntimeError):
    """A bounded, actionable conversion failure; no output was published."""


def _find_runtime():
    # Run the actual owned process, avoiding the distro launcher/oosplash tree.
    binaries = ('/usr/lib/libreoffice/program/soffice.bin', '/usr/lib64/libreoffice/program/soffice.bin')
    office = next((path for path in binaries if Path(path).is_file()), None)
    if office is None:
        launcher = shutil.which('libreoffice') or shutil.which('soffice')
        if launcher:
            sibling = Path(launcher).resolve().parent / 'soffice.bin'
            office = str(sibling) if sibling.is_file() else launcher
    python = '/usr/bin/python3' if Path('/usr/bin/python3').is_file() else shutil.which('python3')
    if not office or not python:
        raise OfficeConversionError('LibreOffice and system Python with python3-uno are required in the document sandbox.')
    return office, python


def _stop_owned(process):
    if process is not None and process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)


def _office_process_running(pid):
    """The UNO client cannot waitpid its sibling; /proc also detects zombies."""
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
        raise ValueError('Office worker requires its owned process identifier.')
    try:
        status = Path(f'/proc/{pid}/stat').read_text()
    except FileNotFoundError:
        return False
    # The command name may itself include spaces or parentheses.
    state = status.rsplit(')', 1)[1].strip().split()[0]
    return state not in {'Z', 'X'}


def _office_diagnostic(process, log):
    """Surface a bounded tail, keeping subprocess output off the live console."""
    code = process.poll() if process is not None else None
    log.seek(0, os.SEEK_END)
    size = log.tell()
    # Leave room for the exit code and UNO detail in the runner's 1500-char error.
    log.seek(max(0, size - 1000))
    tail = log.read(1000).decode('utf8', errors='replace').strip()
    detail = f'Office exit code: {code}.' if code is not None else 'Office process is still running.'
    return detail + (' Startup output: ' + tail if tail else ' No startup output was captured.')


def office_convert(source: Path, output: Path, *, recalculate=False, timeout=180) -> dict:
    """Convert to a new PDF/XLSX using a private local pipe and user profile.

    ``calculation_verified`` describes observed recalculation and complete,
    error-free persisted formula caches, never business-logic correctness.
    PDF exports carry ``calculation_verified: false`` because PDF has no caches.
    """
    if __package__:
        from .document_spreadsheets import _exclusive_publish, inspect_workbook
    else:  # Trusted runner imports the reviewed files from its flat /skills mount.
        from document_spreadsheets import _exclusive_publish, inspect_workbook
    source, output = Path(source), Path(output)
    if os.environ.get('PANDORA_DOCUMENT_OFFICE_SANDBOX') != '1':
        raise OfficeConversionError('Office conversion requires the dedicated networkless document sandbox.')
    if not isinstance(recalculate, bool):
        raise ValueError('recalculate must be true or false.')
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not 1 <= timeout <= 900:
        raise ValueError('Office timeout must be between 1 and 900 seconds.')
    if not source.is_file() or source.is_symlink():
        raise ValueError('Office source must be a regular file, not a symlink.')
    supported = {'.xlsx', '.ods', '.docx', '.odt', '.pptx', '.odp'}
    if source.suffix.lower() not in supported or output.suffix.lower() not in {'.pdf', '.xlsx'}:
        raise ValueError('Office supports docx/odt, pptx/odp, xlsx/ods inputs and PDF/XLSX outputs.')
    if output.suffix.lower() == '.xlsx' and source.suffix.lower() not in {'.xlsx', '.ods'}:
        raise ValueError('XLSX output requires a spreadsheet source.')
    if recalculate and source.suffix.lower() not in {'.xlsx', '.ods'}:
        raise ValueError('Recalculation requires a spreadsheet source.')
    if output.exists() or output.is_symlink():
        raise FileExistsError(f'Output already exists: {output}')
    office, python = _find_runtime()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.pandora-office-', dir=output.parent) as folder:
        directory = Path(folder)
        profile = directory / 'profile'
        profile.mkdir()
        staged = directory / ('converted' + output.suffix.lower())
        pipe = 'pandora_' + uuid.uuid4().hex
        request = {'source': str(source.resolve()), 'output': str(staged.resolve()), 'pipe': pipe, 'recalculate': recalculate}
        command = [office, '-env:UserInstallation=' + profile.resolve().as_uri(), '--headless', '--invisible',
                   '--nodefault', '--norestore', '--nolockcheck', '--nofirststartwizard', '--nocrashreport',
                   '--accept=pipe,name=' + pipe + ';urp;StarOffice.ComponentContext']
        process = None
        startup_log = tempfile.TemporaryFile(mode='w+b', dir=directory)
        try:
            deadline = time.monotonic() + timeout
            for attempt in range(3):
                # The real binary may request exit 81 to finish initializing a
                # fresh user profile. Reproduce the launcher's bounded restart
                # while retaining direct ownership of every Office process.
                if time.monotonic() >= deadline:
                    raise subprocess.TimeoutExpired(command, timeout)
                process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=startup_log,
                                           stderr=subprocess.STDOUT, shell=False)
                request['office_pid'] = process.pid
                code = process.poll()
                if code is not None:
                    if code == 81 and attempt < 2:
                        continue
                    raise OfficeConversionError('LibreOffice exited during startup. ' + _office_diagnostic(process, startup_log))
                completed = subprocess.run([python, '-I', '-B', str(Path(__file__).resolve()), '--uno-worker'],
                    input=json.dumps(request), text=True, capture_output=True,
                    timeout=max(0.01, deadline - time.monotonic()), shell=False)
                if completed.returncode:
                    if process.poll() == 81 and attempt < 2:
                        continue
                    detail = (completed.stderr or completed.stdout or 'UNO worker exited without details').strip()[-350:]
                    raise OfficeConversionError('LibreOffice conversion failed. ' + _office_diagnostic(process, startup_log) + ' UNO: ' + detail)
                break
            try:
                status = json.loads(completed.stdout)
            except (ValueError, TypeError) as exc:
                raise OfficeConversionError('Office worker returned an invalid conversion report.') from exc
            if not isinstance(status, dict) or status.get('converted') is not True or status.get('recalculated') is not recalculate:
                raise OfficeConversionError('Office worker did not confirm the requested conversion/calculation.')
            if not staged.is_file() or staged.is_symlink() or staged.stat().st_size == 0:
                raise OfficeConversionError('Office produced no usable output.')
            if output.suffix.lower() == '.xlsx':
                try:
                    inspection = inspect_workbook(staged)
                except Exception as exc:
                    raise OfficeConversionError('Office produced an invalid XLSX workbook.') from exc
                verified = bool(recalculate and inspection['missing_cached_formula_count'] == 0 and inspection['formula_error_count'] == 0)
                report = dict(inspection)
                report.update(calculation_verified=verified, recalculated=recalculate,
                              calculation_status='recalculated; persisted caches checked' if recalculate else 'converted; calculation not requested')
                # Formula errors are a reportable artifact result, not a false success claim.
                report['formula_results_verified'] = verified
            else:
                with staged.open('rb') as stream:
                    if stream.read(5) != b'%PDF-':
                        raise OfficeConversionError('Office produced an invalid PDF file.')
                report = {'format': 'pdf', 'bytes': staged.stat().st_size,
                          'sha256': hashlib.sha256(staged.read_bytes()).hexdigest(),
                          'recalculated': recalculate, 'calculation_verified': False,
                          'calculation_status': 'PDF does not expose formula caches'}
            _exclusive_publish(staged, output)
            report.update(path=str(output), source=str(source), converted=True, converter='LibreOffice/UNO',
                          macro_execution='never', external_updates='disabled', transport='local_pipe')
            return report
        except subprocess.TimeoutExpired as exc:
            raise OfficeConversionError(f'LibreOffice conversion exceeded its {timeout:g}-second timeout. '
                                        + _office_diagnostic(process, startup_log)) from exc
        except OSError as exc:
            if isinstance(exc, FileExistsError):
                raise
            raise OfficeConversionError(f'Office process could not run: {exc}') from exc
        finally:
            try:
                _stop_owned(process)
            finally:
                startup_log.close()


def _uno_worker(request):
    """Executed by system Python, where the distribution's UNO bridge lives."""
    import time
    import uno
    from com.sun.star.beans import PropertyValue
    def properties(**values):
        result = []
        for name, value in values.items():
            item = PropertyValue()
            item.Name, item.Value = name, value
            result.append(item)
        return tuple(result)
    local = uno.getComponentContext()
    resolver = local.ServiceManager.createInstanceWithContext('com.sun.star.bridge.UnoUrlResolver', local)
    deadline = time.monotonic() + 45
    context = None
    while context is None:
        if not _office_process_running(request['office_pid']):
            raise RuntimeError('The owned LibreOffice process exited before its private UNO pipe became ready.')
        try:
            context = resolver.resolve('uno:pipe,name=' + request['pipe'] + ';urp;StarOffice.ComponentContext')
        except Exception:
            if time.monotonic() >= deadline:
                raise RuntimeError('Could not connect to the private LibreOffice pipe within 45 seconds.')
            time.sleep(0.1)
    desktop = context.ServiceManager.createInstanceWithContext('com.sun.star.frame.Desktop', context)
    document = None
    try:
        # NEVER_EXECUTE and NO_UPDATE are UNO constants, not guessed numeric values.
        load = properties(Hidden=True, ReadOnly=True,
                          MacroExecutionMode=uno.getConstantByName('com.sun.star.document.MacroExecMode.NEVER_EXECUTE'),
                          UpdateDocMode=uno.getConstantByName('com.sun.star.document.UpdateDocMode.NO_UPDATE'),
                          AskUpdate=False, UpdateLinks=False)
        document = desktop.loadComponentFromURL(Path(request['source']).as_uri(), '_blank', 0, load)
        if document is None:
            raise RuntimeError('LibreOffice could not load the document.')
        spreadsheet = document.supportsService('com.sun.star.sheet.SpreadsheetDocument')
        presentation = document.supportsService('com.sun.star.presentation.PresentationDocument')
        if request['recalculate']:
            if not spreadsheet:
                raise RuntimeError('The loaded document is not a spreadsheet.')
            document.calculateAll()
        if request['output'].lower().endswith('.xlsx'):
            if not spreadsheet:
                raise RuntimeError('XLSX export requires a spreadsheet.')
            filter_name = 'Calc MS Excel 2007 XML'
        else:
            filter_name = 'calc_pdf_Export' if spreadsheet else ('impress_pdf_Export' if presentation else 'writer_pdf_Export')
        document.storeToURL(Path(request['output']).as_uri(), properties(FilterName=filter_name, Overwrite=False))
        return {'converted': True, 'recalculated': request['recalculate'], 'filter': filter_name}
    finally:
        if document is not None:
            try:
                document.close(True)
            except Exception:
                document.dispose()
        desktop.terminate()


if __name__ == '__main__':
    if sys.argv[1:] != ['--uno-worker'] or os.environ.get('PANDORA_DOCUMENT_OFFICE_SANDBOX') != '1':
        raise SystemExit('This is a trusted document-sandbox helper, not a general command runner.')
    try:
        print(json.dumps(_uno_worker(json.load(sys.stdin))))
    except Exception as error:
        print(f'{type(error).__name__}: {error}', file=sys.stderr)
        raise SystemExit(1)
