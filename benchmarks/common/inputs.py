"""Expected SHA-256 of each canonical request stream in the paper."""
from backend.workloads.io import load_workload

SYNTHETIC = {
    's64': 'b6505c8043df82d5c6482bdaa016f71b1f88c27041909fb73e7f4e540279cdb8',
    's128': '9d4fce2ba9842539ec2dc0636388011a40951ed9cc2ff19b7547b8911a8cd174',
    's256': '09aab77d23f617845b8f43f5d3cf36a11ad741e08ae2449a9b2baa6d029b15f0',
    's512': '78533a4e88853a10b2d41cd7465feda398e863ff8def7634d481f2b720cd43e6',
    's1024': '341f8e54fe7774658766db631ced20f42e22bae042ce2d14dd634ef26bcdf09e',
    's2048': '94f0ff582e2f1d752b966cbce463b83f066e42a273bf80e043c4e54df55f9102',
    's4096': '4ac682aeb8c102552a788a2fc2107e8b48a44bc983c85bcdec2968cd47d758a5',
}
SHORT = {
    'public-dev': '287ca8f54243e911986520cc42ab78e223612c5e8368f9958e99c28215536242',
    'public-eval': '3d9bc7126a0a97c59b0dd5fb1d2e8df3d416a95448794becb1e579983532fffa',
    'evolving-short': '169f3f5ae6323b17c0a789720c278e0fdf75e51366cb0c6d871d677809af8c91',
    'candidate-edits': 'fef69e97a842ec861985f3759a4b2041cf57a1466da4a44c45b2cbb758f40609',
}
LONG = {
    'development': '6e1576d3875e1ab017b09922ac3f3e45860015970c0b21da7a28e2680f483e95',
    'pilot': 'cc2ae4dd3b2ca89526af617e8c2e388400a031e230d66ecb73dbd9b0c54b631f',
}
SCHEDULING = {
    'short': 'bdee6d461378518545eb0625c1abb405def23c6a64e68d1f9e9a9f9026bdf059',
    'long': '2760144a2514f94c67040296e61c872f4f215da836c5306494e9933e13020a20',
    'mixed': 'cffb784e702a0b86f91e026c69255221edb835fc36eceba2fb4d588ffae27d11',
}


def verify_inputs(root, expected):
    for name, sha in expected.items():
        _, manifest = load_workload(root / name)
        if manifest['requests_sha256'] != sha:
            raise ValueError(f'{name} differs from the paper workload')


def main():
    import argparse
    from pathlib import Path
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--short', type=Path, required=True)
    parser.add_argument('--long', type=Path, required=True)
    parser.add_argument('--synthetic', type=Path, required=True)
    args = parser.parse_args()
    verify_inputs(args.short, SHORT)
    verify_inputs(args.long, LONG)
    verify_inputs(args.synthetic / 'workloads', SYNTHETIC)
    print('Verified 4 short streams, 2 long streams and 7 synthetic lengths.')


if __name__ == '__main__':
    main()
