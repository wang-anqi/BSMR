import json
import os

def convert_json_to_txt(json_file_path, output_dir=None):
    """
    Reads a JSON file, extracts the 'test_return_mean' data,
    and writes it to a TXT file.

    Each object in 'test_return_mean' should have 'step' and 'value' keys.
    The output format in the TXT file will be:
    step,value

    Args:
        json_file_path (str): The path to the input JSON file.
        output_dir (str, optional): The directory to save the output TXT file. 
                                    If None, saves in the same directory as the JSON file.
    """
    try:
        with open(json_file_path, 'r') as f:
            data = json.load(f)
    except FileNotFoundError:
        print(f"Error: The file {json_file_path} was not found.")
        return
    except json.JSONDecodeError:
        print(f"Error: Could not decode JSON from {json_file_path}.")
        return

    if 'test_return_mean' not in data:
        print(f"Error: 'test_return_mean' key not found in {json_file_path}.")
        return

    test_return_mean_data = data['test_return_mean']

    if not isinstance(test_return_mean_data, list):
        print(f"Error: 'test_return_mean' is not a list in {json_file_path}.")
        return

    # Prepare output file path
    if output_dir is None:
        output_dir = os.path.dirname(json_file_path)
    
    base_name = os.path.basename(json_file_path)
    file_name_without_ext = os.path.splitext(base_name)[0]
    output_txt_path = os.path.join(output_dir, f"{file_name_without_ext}.txt")

    try:
        with open(output_txt_path, 'w') as f_out:
            for item in test_return_mean_data:
                if isinstance(item, dict) and 'step' in item and 'value' in item:
                    step = item['step']
                    value = item['value']
                    f_out.write(f"{step},{value}\n")
                else:
                    print(f"Warning: Skipping invalid item in 'test_return_mean': {item}")
        
        print(f"Successfully converted data to {output_txt_path}")

    except IOError as e:
        print(f"Error writing to file {output_txt_path}: {e}")

if __name__ == '__main__':
    # Example usage:
    # You can change this path to the JSON file you want to convert.
    # Note: You need to provide the full or relative path to your JSON file.
    # For example: 'results/sacred/smac/4m_vs_3m/seed118325353/test_return_mean.json'
    
    # To make it easy to run, let's ask the user for the file path
    json_path = '/home/waq/robust_marl/smpe/belief_scale_0.8_seed3_mpe_SimpleSpread-v0_2026-03-23.json'
    output_path = os.path.dirname(json_path)
    
   
    convert_json_to_txt(json_path)
   

