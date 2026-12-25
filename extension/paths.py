"""Input and output folders. Set them with environment variables."""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
# {circuit}.cap and {circuit}.net, e.g. ARIANE.cap
DATA = os.environ.get('AR_DATA', os.path.join(HERE, '..', 'data'))
OUT = os.environ.get('AR_OUT', os.path.join(HERE, '..', 'results'))
# contest benchmark folders, e.g. ariane/ariane.def (slack guard only)
BENCH = os.environ.get('AR_BENCH', os.path.join(HERE, '..', 'benchmarks'))
# NanGate45 platform folder of OpenROAD-flow-scripts (slack guard only)
TECH = os.environ.get('AR_TECH', os.path.join(HERE, '..', 'nangate45'))
