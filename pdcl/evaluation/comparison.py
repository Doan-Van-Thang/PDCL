# pdcl/evaluation/comparison.py
"""
Algorithm Comparison - Compare PDCL vs DA-CBS

Paper Table 6-9:
- Average ACS
- Success Rate
- Computational Time
- (Nodes expanded for DA-CBS)
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List
import json
from tqdm import tqdm

from ..core.da_cbs import run_dacbs_on_scenario
from ..data.scenario_generator import load_scenario
from .evaluator import PDCLEvaluator


class AlgorithmComparison:
    """
    Compare PDCL vs DA-CBS on benchmark scenarios
    
    Paper Section 6: Simulation experiments
    """
    
    def __init__(self, pdcl_checkpoint: str, device: str = 'cpu'):
        """
        Args:
            pdcl_checkpoint: Path to trained PDCL model
            device: Device for PDCL inference
        """
        self.pdcl_evaluator = PDCLEvaluator(pdcl_checkpoint, device)
        self.device = device
    
    def run_comparison(
        self,
        scenario_dir: Path,
        output_file: str,
        max_scenarios: int = 1000,
        dacbs_time_limit: float = 60.0
    ) -> Dict:
        """
        Run comparison on all scenarios in directory
        
        Args:
            scenario_dir: Directory containing test scenarios
            output_file: Output JSON file for results
            max_scenarios: Maximum number of scenarios to evaluate
            dacbs_time_limit: Time limit for DA-CBS (seconds)
        
        Returns:
            Dict with comparison results
        """
        scenario_files = sorted(list(scenario_dir.glob('*.yaml')))[:max_scenarios]
        
        if not scenario_files:
            raise ValueError(f"No scenarios found in {scenario_dir}")
        
        print(f"\n{'='*70}")
        print(f"Running comparison on {len(scenario_files)} scenarios")
        print(f"Map: {scenario_dir.parent.name}")
        print(f"Agents: {scenario_dir.name}")
        print(f"{'='*70}\n")
        
        results = {
            'pdcl': [],
            'dacbs': []
        }
        
        for scenario_file in tqdm(scenario_files, desc="Evaluating"):
            scenario = load_scenario(str(scenario_file))
            
            # ============================================
            # PDCL Evaluation
            # ============================================
            
            try:
                pdcl_result = self.pdcl_evaluator.evaluate_scenario(
                    str(scenario_file),
                    render=False
                )
                results['pdcl'].append({
                    'success': pdcl_result['success_rate'] == 1.0,
                    'success_rate': pdcl_result['success_rate'],
                    'acs': pdcl_result['average_cs'],
                    'time': pdcl_result.get('time', 0),  # PDCL very fast
                    'steps': pdcl_result['steps']
                })
            except Exception as e:
                print(f"⚠️ PDCL failed on {scenario_file.name}: {e}")
                results['pdcl'].append({
                    'success': False,
                    'success_rate': 0.0,
                    'acs': 0.0,
                    'time': 0,
                    'steps': 0
                })
            
            # ============================================
            # DA-CBS Evaluation
            # ============================================
            
            try:
                dacbs_result = run_dacbs_on_scenario(scenario, time_limit=dacbs_time_limit)
                
                if dacbs_result and dacbs_result['success']:
                    results['dacbs'].append({
                        'success': True,
                        'success_rate': 1.0,  # DA-CBS always succeeds or times out
                        'acs': dacbs_result['acs'],
                        'time': dacbs_result['time'],
                        'nodes_expanded': dacbs_result['nodes_expanded']
                    })
                else:
                    results['dacbs'].append({
                        'success': False,
                        'success_rate': 0.0,
                        'acs': 0.0,
                        'time': dacbs_time_limit,
                        'nodes_expanded': 0
                    })
            except Exception as e:
                print(f"⚠️ DA-CBS failed on {scenario_file.name}: {e}")
                results['dacbs'].append({
                    'success': False,
                    'success_rate': 0.0,
                    'acs': 0.0,
                    'time': dacbs_time_limit,
                    'nodes_expanded': 0
                })
        
        # ============================================
        # COMPUTE SUMMARY STATISTICS (Table 6 format)
        # ============================================
        
        summary = self._compute_summary(results)
        
        # Save results
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump({
                'summary': summary,
                'raw_results': results
            }, f, indent=2)
        
        print(f"\n✅ Results saved to: {output_file}")
        
        return summary
    
    def _compute_summary(self, results: Dict) -> Dict:
        """
        Compute summary statistics theo paper Table 6
        
        Returns:
            Dict with average metrics for both algorithms
        """
        summary = {}
        
        for algo in ['pdcl', 'dacbs']:
            data = results[algo]
            
            # Success rate
            success_rate = np.mean([r['success_rate'] for r in data])

            # Timeout rate
            timeout_rate = 0.0
            if algo == 'dacbs':
                timeout_count = sum(1 for r in data if not r['success'])
                timeout_rate = timeout_count / len(data)
            
            # Average ACS (only for successful runs)
            acs_values = [r['acs'] for r in data if r['success']]
            avg_acs = np.mean(acs_values) if acs_values else 0.0
            
            # Average time
            avg_time = np.mean([r['time'] for r in data])
            
            summary[algo] = {
                'success_rate': float(success_rate),
                'timeout_rate': float(timeout_rate),
                'avg_acs': float(avg_acs),
                'avg_time': float(avg_time),
                'num_scenarios': len(data),
                'num_successful': sum(1 for r in data if r['success']),
                'num_timeout': len(data) - sum(1 for r in data if r['success'])
            }
            
            # DA-CBS specific
            if algo == 'dacbs':
                nodes = [r['nodes_expanded'] for r in data if r['success']]
                summary[algo]['avg_nodes_expanded'] = float(np.mean(nodes)) if nodes else 0.0
        
        return summary


def run_full_benchmark(
    pdcl_checkpoint: str,
    scenario_root: Path,
    output_dir: Path,
    device: str = 'cpu'
):
    """
    Run full benchmark comparison across all maps and agent counts
    
    Paper Table 6-9: Results for 4 maps × 4 agent counts
    """
    comparison = AlgorithmComparison(pdcl_checkpoint, device)
    
    all_results = {}
    
    # Find all scenario directories
    for map_dir in sorted(scenario_root.iterdir()):
        if not map_dir.is_dir():
            continue
        
        map_name = map_dir.name
        all_results[map_name] = {}
        
        for agent_dir in sorted(map_dir.iterdir()):
            if not agent_dir.is_dir():
                continue
            
            agent_count = agent_dir.name
            
            print(f"\n{'='*70}")
            print(f"📊 Evaluating: {map_name} / {agent_count}")
            print(f"{'='*70}")
            
            output_file = output_dir / f'{map_name}_{agent_count}_results.json'
            
            summary = comparison.run_comparison(
                scenario_dir=agent_dir,
                output_file=str(output_file),
                max_scenarios=1000
            )
            
            all_results[map_name][agent_count] = summary
    
    # Save combined results
    combined_file = output_dir / 'all_results.json'
    with open(combined_file, 'w') as f:
        json.dump(all_results, f, indent=2)
    
    # Generate comparison table (like Table 6 in paper)
    df = create_comparison_table(all_results)
    df.to_csv(output_dir / 'comparison_table.csv')
    
    print(f"\n✅ Full benchmark complete!")
    print(f"   Combined results: {combined_file}")
    print(f"   Comparison table: {output_dir / 'comparison_table.csv'}")
    
    return all_results, df


def create_comparison_table(results: Dict) -> pd.DataFrame:
    """
    Create comparison table like Table 6 in paper
    
    Format:
    | Map | Agents | PDCL_ACS | DACBS_ACS | PDCL_Time | DACBS_Time |
    """
    rows = []
    
    for map_name, agent_results in results.items():
        for agent_count, summary in agent_results.items():
            row = {
                'Map': map_name,
                'Agents': agent_count.replace('agents_', ''),
                'PDCL_ACS': summary['pdcl']['avg_acs'],
                'DACBS_ACS': summary['dacbs']['avg_acs'],
                'PDCL_SuccessRate': summary['pdcl']['success_rate'],
                'DACBS_SuccessRate': summary['dacbs']['success_rate'],
                'PDCL_Time': summary['pdcl']['avg_time'],
                'DACBS_Time': summary['dacbs']['avg_time']
            }
            rows.append(row)
    
    df = pd.DataFrame(rows)
    return df