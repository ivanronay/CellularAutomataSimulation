import csv
import os
import matplotlib.pyplot as plt

def load_data(filename):
    data = []
    with open(filename, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            data.append({
                'Width': int(row['Width']),
                'Height': int(row['Height']),
                'WG_Size': int(row['WG_Size']),
                'Update_ms': float(row['Update_ms']),
                'Render_ms': float(row['Render_ms']),
                'ReadBuffer_ms': float(row['ReadBuffer_ms']),
                'Total_Interop_ms': float(row['Total_Interop_ms']),
                'Total_NonInterop_ms': float(row['Total_NonInterop_ms']),
            })
    return data

def plot_scaling(data, wg_size):
    # Filter by wg_size
    filtered = [d for d in data if d['WG_Size'] == wg_size]
    
    pixels = [d['Width'] * d['Height'] for d in filtered]
    labels = [f"{d['Width']}x{d['Height']}" for d in filtered]
    
    interop = [d['Total_Interop_ms'] for d in filtered]
    noninterop = [d['Total_NonInterop_ms'] for d in filtered]
    
    plt.figure(figsize=(10, 6))
    plt.plot(labels, interop, marker='o', label='Interop (Update + Render to GL)', color='green')
    plt.plot(labels, noninterop, marker='x', label='Non-Interop (Update + CPU Readback)', color='red')
    
    plt.title(f'Performance Scaling vs Grid Size (Work-group: {wg_size}x{wg_size})')
    plt.xlabel('Grid Size')
    plt.ylabel('Time per frame (ms)')
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig('docs/plots/scaling_comparison.png')
    plt.close()

def plot_wg_comparison(data, width):
    filtered = [d for d in data if d['Width'] == width]
    
    wg_sizes = [f"{d['WG_Size']}x{d['WG_Size']}" for d in filtered]
    update_times = [d['Update_ms'] for d in filtered]
    
    plt.figure(figsize=(8, 5))
    plt.bar(wg_sizes, update_times, color='skyblue')
    plt.title(f'Game of Life Update Kernel Time vs Work-Group Size\n(Grid: {width}x{filtered[0]["Height"]})')
    plt.xlabel('Work-Group Size')
    plt.ylabel('Update Kernel Time (ms)')
    plt.grid(axis='y')
    plt.tight_layout()
    plt.savefig('docs/plots/wg_comparison.png')
    plt.close()
    
def plot_breakdown(data, wg_size):
    filtered = [d for d in data if d['WG_Size'] == wg_size]
    
    labels = [f"{d['Width']}x{d['Height']}" for d in filtered]
    update = [d['Update_ms'] for d in filtered]
    render = [d['Render_ms'] for d in filtered]
    readback = [d['ReadBuffer_ms'] for d in filtered]
    
    plt.figure(figsize=(10, 6))
    plt.bar(labels, update, label='Update Kernel', color='blue')
    plt.bar(labels, render, bottom=update, label='Render Kernel (Interop)', color='cyan')
    
    # Just to show readback overhead comparison, we plot it separately or as a line
    plt.plot(labels, readback, color='red', marker='s', linewidth=2, label='CPU Readback Overhead (Non-Interop)')
    
    plt.title(f'Time Breakdown per Frame (Work-group: {wg_size}x{wg_size})')
    plt.xlabel('Grid Size')
    plt.ylabel('Time (ms)')
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig('docs/plots/time_breakdown.png')
    plt.close()

if __name__ == '__main__':
    os.makedirs('docs/plots', exist_ok=True)
    
    try:
        data = load_data('benchmark_results.csv')
        plot_scaling(data, wg_size=16)
        plot_wg_comparison(data, width=1024)
        plot_breakdown(data, wg_size=16)
        print("Plots successfully generated in docs/plots/")
    except FileNotFoundError:
        print("Error: benchmark_results.csv not found. Please run the benchmark executable first.")
