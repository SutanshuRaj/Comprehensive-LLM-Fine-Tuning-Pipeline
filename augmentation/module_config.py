"""
Module Configuration Examples

This file provides example configurations for the augmentation module.
Users should customize these for their specific domain and use case.
"""

import os
from augmentation.augmentor import ModuleConfig
from config.settings import TESTCASES_COLLECTION, DOMAIN_NAME


# =============================================================================
# Example Configurations
# =============================================================================
# These are examples showing how to configure different modules.
# Customize or add your own configurations as needed.

# Generic default configuration
DEFAULT_CONFIG = ModuleConfig(
    name="Default",
    collection=TESTCASES_COLLECTION or "testcases",
    output_dir="augmentation_output",
    domain_context=f"{DOMAIN_NAME} processes and workflows"
)

# Example domain-specific configurations
# Uncomment and customize as needed for your use case

# SUPPORT_CONFIG = ModuleConfig(
#     name="Support",
#     collection="support_testcases",
#     output_dir="augmentation_output_support",
#     domain_context="customer support and troubleshooting"
# )

# DOCUMENTATION_CONFIG = ModuleConfig(
#     name="Documentation",
#     collection="docs_testcases",
#     output_dir="augmentation_output_docs",
#     domain_context="technical documentation and user guides"
# )

# API_CONFIG = ModuleConfig(
#     name="API",
#     collection="api_testcases",
#     output_dir="augmentation_output_api",
#     domain_context="API integration and development"
# )


def get_config(module_name: str = None) -> ModuleConfig:
    """
    Get the configuration for a specific module.

    Args:
        module_name: Module name (case-insensitive) or None for default

    Returns:
        ModuleConfig for the specified module

    Example:
        >>> config = get_config("support")
        >>> config = get_config()  # Returns DEFAULT_CONFIG
    """
    if not module_name:
        return DEFAULT_CONFIG

    module_name_lower = module_name.lower()

    # Define your module configurations here
    configs = {
        "default": DEFAULT_CONFIG,
        # Add your custom configurations:
        # "support": SUPPORT_CONFIG,
        # "documentation": DOCUMENTATION_CONFIG,
        # "api": API_CONFIG,
    }

    if module_name_lower not in configs:
        # If not found, create a dynamic config
        return ModuleConfig(
            name=module_name,
            collection=f"{module_name_lower}_testcases",
            output_dir=f"augmentation_output_{module_name_lower}",
            domain_context=f"{module_name} processes and workflows"
        )

    return configs[module_name_lower]


def create_config(
    name: str,
    collection: str = None,
    output_dir: str = None,
    domain_context: str = None
) -> ModuleConfig:
    """
    Create a custom module configuration.

    Args:
        name: Module name
        collection: Qdrant collection name (defaults to {name}_testcases)
        output_dir: Output directory (defaults to augmentation_output_{name})
        domain_context: Domain context for prompts

    Returns:
        ModuleConfig instance

    Example:
        >>> config = create_config(
        ...     name="MyModule",
        ...     collection="my_testcases",
        ...     domain_context="enterprise software testing"
        ... )
    """
    name_lower = name.lower()
    return ModuleConfig(
        name=name,
        collection=collection or f"{name_lower}_testcases",
        output_dir=output_dir or f"augmentation_output_{name_lower}",
        domain_context=domain_context or f"{name} processes and workflows"
    )
