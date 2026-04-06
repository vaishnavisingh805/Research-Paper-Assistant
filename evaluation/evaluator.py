"""
Evaluation module for comparing RAG configurations.
Measures retrieval quality, answer quality, and performance metrics.
"""

import time
import json
import os
import sys
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from rag.pipeline import RAGPipeline, PipelineConfig


class RAGEvaluator:
    """
    Evaluates and compares different RAG pipeline configurations.
    Runs the same queries across multiple configs and compares results.
    """
    
    def __init__(self):
        self.results = []
    
    def evaluate_config(self, pipeline_config: PipelineConfig, 
                        queries: list) -> list:
        """
        Evaluate a single pipeline configuration on a set of queries.
        
        Args:
            pipeline_config: Configuration to evaluate
            queries: List of query strings
            
        Returns:
            List of result dicts
        """
        print(f"\n{'='*60}")
        print(f"Evaluating: {pipeline_config.get_label()}")
        print(f"{'='*60}")
        
        pipeline = RAGPipeline(pipeline_config)
        config_results = []
        
        for i, query in enumerate(queries, 1):
            print(f"\n  Query {i}/{len(queries)}: {query[:60]}...")
            
            try:
                result = pipeline.query(query)
                
                # Calculate quality metrics
                metrics = self._compute_metrics(result)
                
                config_results.append({
                    "query": query,
                    "config": pipeline_config.get_label(),
                    "answer": result["answer"],
                    "num_sources": len(result["sources"]),
                    "avg_retrieval_score": metrics["avg_retrieval_score"],
                    "max_retrieval_score": metrics["max_retrieval_score"],
                    "min_retrieval_score": metrics["min_retrieval_score"],
                    "answer_length": metrics["answer_length"],
                    "has_citations": metrics["has_citations"],
                    "embedding_time": result["timings"]["embedding_time"],
                    "retrieval_time": result["timings"]["retrieval_time"],
                    "generation_time": result["timings"]["generation_time"],
                    "total_time": result["timings"]["total_time"],
                    "embedding_model": pipeline_config.embedding_model,
                    "vector_store": pipeline_config.vector_store,
                    "llm_model": pipeline_config.llm_model,
                    "chunk_strategy": pipeline_config.chunk_strategy,
                    "chunk_size": pipeline_config.chunk_size,
                    "top_k": pipeline_config.top_k,
                })
                
                print(f"    ✓ Answer length: {metrics['answer_length']} chars, "
                      f"Time: {result['timings']['total_time']}s")
                
            except Exception as e:
                print(f"    ✗ Error: {e}")
                config_results.append({
                    "query": query,
                    "config": pipeline_config.get_label(),
                    "answer": f"ERROR: {str(e)}",
                    "error": True
                })
        
        self.results.extend(config_results)
        return config_results
    
    def compare_configs(self, configs: list, queries: list) -> pd.DataFrame:
        """
        Compare multiple pipeline configurations on the same queries.
        
        Args:
            configs: List of PipelineConfig instances
            queries: List of query strings
            
        Returns:
            Pandas DataFrame with comparison results
        """
        self.results = []  # Reset
        
        for cfg in configs:
            self.evaluate_config(cfg, queries)
        
        if not self.results:
            return pd.DataFrame()
        
        df = pd.DataFrame(self.results)
        return df
    
    def get_summary_table(self) -> pd.DataFrame:
        """
        Get a summary table aggregating results per configuration.
        
        Returns:
            DataFrame with averaged metrics per config
        """
        if not self.results:
            return pd.DataFrame()
        
        df = pd.DataFrame(self.results)
        
        # Filter out errors
        df_valid = df[~df.get("error", False).fillna(False)]
        
        if df_valid.empty:
            return pd.DataFrame()
        
        summary = df_valid.groupby("config").agg({
            "avg_retrieval_score": "mean",
            "answer_length": "mean",
            "has_citations": "mean",
            "embedding_time": "mean",
            "retrieval_time": "mean",
            "generation_time": "mean",
            "total_time": "mean",
        }).round(3)
        
        summary.columns = [
            "Avg Retrieval Score",
            "Avg Answer Length",
            "Citation Rate",
            "Avg Embed Time (s)",
            "Avg Retrieval Time (s)",
            "Avg Generation Time (s)",
            "Avg Total Time (s)",
        ]
        
        return summary
    
    def save_results(self, output_dir: str = None):
        """
        Save evaluation results to CSV and markdown.
        
        Args:
            output_dir: Directory to save results (default: ./evaluation_results/)
        """
        if output_dir is None:
            output_dir = os.path.join(config.BASE_DIR, "evaluation_results")
        
        os.makedirs(output_dir, exist_ok=True)
        
        if not self.results:
            print("No results to save.")
            return
        
        # Save raw results
        df = pd.DataFrame(self.results)
        csv_path = os.path.join(output_dir, "raw_results.csv")
        df.to_csv(csv_path, index=False)
        print(f"  ✓ Raw results saved to {csv_path}")
        
        # Save summary
        summary = self.get_summary_table()
        if not summary.empty:
            summary_path = os.path.join(output_dir, "summary.csv")
            summary.to_csv(summary_path)
            print(f"  ✓ Summary saved to {summary_path}")
            
            # Also save as markdown
            md_path = os.path.join(output_dir, "comparison_report.md")
            with open(md_path, "w", encoding="utf-8") as f:
                f.write("# RAG Configuration Comparison Report\n\n")
                f.write("## Summary\n\n")
                f.write(summary.to_markdown())
                f.write("\n\n## Detailed Results\n\n")
                
                for _, row in df.iterrows():
                    if row.get("error"):
                        continue
                    f.write(f"### Query: {row['query']}\n\n")
                    f.write(f"**Config:** {row['config']}\n\n")
                    f.write(f"**Answer:** {row['answer'][:500]}...\n\n")
                    f.write(f"- Retrieval Score: {row.get('avg_retrieval_score', 'N/A')}\n")
                    f.write(f"- Total Time: {row.get('total_time', 'N/A')}s\n")
                    f.write(f"---\n\n")
            
            print(f"  ✓ Report saved to {md_path}")
    
    def _compute_metrics(self, result: dict) -> dict:
        """Compute quality metrics from a query result."""
        scores = result.get("retrieval_scores", [])
        answer = result.get("answer", "")
        
        return {
            "avg_retrieval_score": round(sum(scores) / len(scores), 4) if scores else 0,
            "max_retrieval_score": round(max(scores), 4) if scores else 0,
            "min_retrieval_score": round(min(scores), 4) if scores else 0,
            "answer_length": len(answer),
            "has_citations": 1 if "[Source" in answer else 0,
        }
