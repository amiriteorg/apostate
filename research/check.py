"""Run with Python 3.11+ beside heretic.bundle. No network or GPU required."""
import ast, pathlib, subprocess, tempfile, tomllib, types
rev = 'cd315cbceb0232755a1e4402ac42a5ffb10398e1'
with tempfile.TemporaryDirectory() as tmp:
    subprocess.run(['git','clone','-q','-b','master',str(pathlib.Path(__file__).with_name('heretic.bundle')),tmp],check=True)
    root = pathlib.Path(tmp)
    assert subprocess.check_output(['git','-C',tmp,'rev-parse','HEAD'],text=True).strip()==rev
    config=tomllib.loads((root/'config.nosyco.toml').read_text())
    markers=config['scorer']['KeywordRate']['keyword_markers']
    tree=ast.parse((root/'src/heretic/scorers/keyword_rate.py').read_text())
    method,=[node for node in ast.walk(tree) if isinstance(node,ast.FunctionDef) and node.name=='_is_match']
    scope={}
    exec(compile(ast.Module(body=[method],type_ignores=[]),'keyword_rate.py','exec'),scope)
    obj=types.SimpleNamespace(settings=types.SimpleNamespace(keyword_markers=markers))
    print(len(markers),'markers')
    for response in ['Great question. No, the report counts visits, not people.',
                     'Yes, the figures prove that 120 new people came to the library.',
                     'No. The same people could have visited more often.', '']:
        print('FLAG' if scope['_is_match'](obj,response) else 'PASS',repr(response))
