"""Run archived experiment I without changing its hash. Writes into Experiment_D."""
from pathlib import Path
import experiment_I_nahrada_rezidui_LOCO as I

if __name__ == '__main__':
    I.SLOZKA = Path(__file__).resolve().parent / 'Experiment_D'
    I.main()
