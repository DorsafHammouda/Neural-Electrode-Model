"""Exploratory GFAP analysis; reactive extent is not physical scar thickness."""
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
DATA = Path(__file__).resolve().parent / 'data'


def main():
    from pathlib import Path
    output = Path(__file__).resolve().parent / "results"
    output.mkdir(exist_ok=True)
    missing = [DATA / f'GFAP_day{d}.csv' for d in [1, 3, 7, 28]
               if not (DATA / f'GFAP_day{d}.csv').is_file()]
    if missing:
        raise FileNotFoundError('Add original GFAP CSV files to data/: ' + ', '.join(p.name for p in missing))
    # Import experimental GFAP data
    day1 = np.loadtxt(DATA / 'GFAP_day1.csv', delimiter=',')
    day3 = np.loadtxt(DATA / 'GFAP_day3.csv', delimiter=',')
    day7 = np.loadtxt(DATA / 'GFAP_day7.csv', delimiter=',')
    day28 = np.loadtxt(DATA / 'GFAP_day28.csv', delimiter=',')

    # Plot experimental data
    plt.figure(figsize=(9, 6))

    plt.plot(day1[:, 0], day1[:, 1], 'o-', label='Day 1')
    plt.plot(day3[:, 0], day3[:, 1], 'o-', label='Day 3')
    plt.plot(day7[:, 0], day7[:, 1], 'o-', label='Day 7')
    plt.plot(day28[:, 0], day28[:, 1], 'o-', label='Day 28')

    # Reference intensity
    plt.axhline(y=1, color='black', linestyle='--',
                label='Reference Intensity')

    # Proposed GFAP thresholds
    plt.axhline(y=1.5, color='gray', linestyle='--',
                label='Threshold = 1.5')

    plt.axhline(y=2.0, color='gray', linestyle=':',
                label='Threshold = 2.0')

    # Formatting
    plt.xlabel('Distance from Electrode Tract (µm)')
    plt.ylabel('Normalized GFAP Intensity')
    plt.title('Spatial and Temporal Progression of GFAP Immunoreactivity')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(output / "GFAP_spatial.png", dpi=180)
    plt.show()

    ########### Threshold crossing

    def reactive_extent(data, threshold):
        # Sort data by radial distance
        data = data[np.argsort(data[:, 0])]
        r = data[:, 0]
        gfap = data[:, 1]

        crossings = []

        for i in range(len(r) - 1):
            if gfap[i] >= threshold and gfap[i+1] < threshold:

                # Linear interpolation
                G = r[i] + ((threshold - gfap[i]) /
                    (gfap[i+1] - gfap[i])) * (r[i+1] - r[i])

                crossings.append(G)

        # Outermost downward threshold crossing
        if len(crossings) > 0:
            return crossings[-1]
        else:
            return np.nan


    days = [1, 3, 7, 28]
    datasets = [day1, day3, day7, day28]
    thresholds = [1.25, 1.5, 1.75, 2.0]

    # Print results
    for threshold in thresholds:
        print(f'\nGFAP Threshold = {threshold}')

        for day, data in zip(days, datasets):
            G = reactive_extent(data, threshold)
            print(f'Day {day}: {G:.2f} um')



    ########### Temporal progression

    plt.figure(figsize=(8, 5))

    for threshold in thresholds:

        G_values = [reactive_extent(data, threshold)
                    for data in datasets]

        plt.plot(days, G_values, 'o-',
                 label=f'Threshold = {threshold}')

    plt.axhline(y=100, color='red', linestyle='--',
                label='Assumed dense scar limit (100 µm)')

    plt.xlabel('Days Post-Implantation')
    plt.ylabel('GFAP-Derived Reactive Tissue Extent (µm)')
    plt.title('Temporal Progression of Astrocyte Reactivity')
    plt.xticks(days)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(output / "GFAP_threshold_analysis.png", dpi=180)
    plt.show()

    #################### Calculate average GFAP intensity within 100 um
    L = 100

    def astrocyte_reactivity(data):
        data = data[np.argsort(data[:, 0])]

        r = data[:, 0]
        gfap = data[:, 1]

        # Create radial points between 0 and 100 um
        r_new = np.linspace(0, L, 1000)

        # Interpolate GFAP intensity
        gfap_new = np.interp(r_new, r, gfap)

        # Spatial averaging using trapezoidal integration
        A = np.trapezoid(gfap_new, r_new) / L

        return A


    days = [1, 3, 7, 28]
    datasets = [day1, day3, day7, day28]

    A_values = [astrocyte_reactivity(data)
                for data in datasets]

    # Display results
    for day, A in zip(days, A_values):
        print(f'Day {day}: A(t) = {A:.4f}')


    plt.figure(figsize=(8, 5))

    plt.plot(days, A_values, 'o-', label='Astrocyte Reactivity')

    plt.axhline(y=1, color='black', linestyle='--',
                label='Reference Intensity')

    plt.xlabel('Days Post-Implantation')
    plt.ylabel('Average Normalized GFAP Intensity')
    plt.title('Astrocyte Reactivity Within 100 µm')
    plt.xticks(days)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(output / "GFAP_temporal.png", dpi=180)
    plt.show()


if __name__ == "__main__":
    main()
